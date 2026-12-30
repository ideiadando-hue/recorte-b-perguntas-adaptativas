import { readFileSync } from "node:fs";
import * as tf from "@tensorflow/tfjs";
import { makeContext } from "./context.js";
import { dividirRespondentes, montarPares } from "./dataset.js";
import { criarModelo, treinarModelo } from "./model.js";
import { calcularAuc } from "./metrics.js";
import { encodePergunta, encodeRespondente } from "./encode.js";

const k = 8;
const epochs = 20;

const perguntas = JSON.parse(readFileSync("data/perguntas.json", "utf8"));
const respondentes = JSON.parse(readFileSync("data/respondentes.json", "utf8"));
const context = makeContext(perguntas, respondentes);
const { treino, teste } = dividirRespondentes(respondentes, 0.2);

function cosseno(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;

  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }

  if (na === 0 || nb === 0) return 0;

  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function vetorDaPergunta(pergunta) {
  return Array.from(tf.tidy(() => encodePergunta(pergunta, context).dataSync()));
}

function vetorDoRespondente(respondente) {
  return Array.from(
    tf.tidy(() => encodeRespondente(respondente, context, { periodo: "respostas1" }).dataSync())
  );
}

function zerarPerfil(vetor) {
  return [...new Array(context.dimPerfil).fill(0), ...vetor.slice(context.dimPerfil)];
}

function scorerCosseno() {
  const vetores = context.perguntas.map(vetorDaPergunta);

  return (respondente) => {
    const historico = vetorDoRespondente(respondente).slice(context.dimPerfil);
    return vetores.map((vp) => cosseno(historico, vp));
  };
}

function scorerModelo(model, { semPerfil = false } = {}) {
  return (respondente) => {
    let vetorRespondente = vetorDoRespondente(respondente);
    if (semPerfil) vetorRespondente = zerarPerfil(vetorRespondente);

    const linhas = context.perguntas.map((pergunta) => [
      ...vetorRespondente,
      ...vetorDaPergunta(pergunta)
    ]);

    const xs = tf.tensor2d(linhas, [linhas.length, context.dimRespondente + context.dimPergunta]);
    const saida = model.predict(xs);
    const scores = Array.from(saida.dataSync());

    xs.dispose();
    saida.dispose();

    return scores;
  };
}

function avaliar(nome, scorer) {
  const aucs = [];
  const hits = [];

  for (const respondente of teste) {
    const respondeu = new Set(respondente.respostas2 ?? []);
    const scores = scorer(respondente);

    aucs.push(
      calcularAuc(
        context.perguntas.map((pergunta, i) => ({
          score: scores[i],
          label: respondeu.has(pergunta.id) ? 1 : 0
        }))
      )
    );

    const top = context.perguntas
      .map((pergunta, i) => ({ id: pergunta.id, score: scores[i] }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);

    hits.push(top.reduce((t, item) => t + (respondeu.has(item.id) ? 1 : 0), 0));
  }

  const media = (lista) => lista.reduce((a, b) => a + b, 0) / lista.length;

  console.log(
    `${nome.padEnd(24)} AUC ${media(aucs).toFixed(3)}  hits ${media(hits).toFixed(2)} de ${k}`
  );
}

const trainData = montarPares(treino, context);
const modelComPerfil = criarModelo(trainData.dimensao);
await treinarModelo(modelComPerfil, trainData, { epochs, batchSize: 32 });

const trainSemPerfil = montarPares(treino, context, "respostas2", {
  transformarRespondente: zerarPerfil
});
const modelSemPerfil = criarModelo(trainSemPerfil.dimensao);
await treinarModelo(modelSemPerfil, trainSemPerfil, { epochs, batchSize: 32 });

console.log("\nablacao [mesmo split, mesmas 20 epocas]");
avaliar("modelo com perfil", scorerModelo(modelComPerfil));
avaliar("modelo sem perfil", scorerModelo(modelSemPerfil, { semPerfil: true }));
avaliar("cosseno do historico", scorerCosseno());