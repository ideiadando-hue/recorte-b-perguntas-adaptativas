import { readFileSync } from "node:fs";
import * as tf from "@tensorflow/tfjs";
import { makeContext } from "./context.js";
import { dividirRespondentes, montarPares } from "./dataset.js";
import { criarModelo, treinarModelo, pontuarPerguntas } from "./model.js";
import { encodePergunta, encodeRespondente } from "./encode.js";
import {
  conectar,
  fechar,
  prepararBanco,
  gravarPerguntas,
  gravarRespondentes,
  perguntasProximas
} from "./vectorDb.js";

const k = 8;

const perguntas = JSON.parse(readFileSync("data/perguntas.json", "utf8"));
const respondentes = JSON.parse(readFileSync("data/respondentes.json", "utf8"));
const context = makeContext(perguntas, respondentes);
const porId = new Map(perguntas.map((p) => [p.id, p]));

const { treino, teste } = dividirRespondentes(respondentes, 0.2);

const trainData = montarPares(treino, context);
const model = criarModelo(trainData.dimensao);
await treinarModelo(model, trainData, { epochs: 20, batchSize: 32 });

const vetorPergunta = (pergunta) =>
  Array.from(tf.tidy(() => encodePergunta(pergunta, context)).dataSync());

const vetorRespondente = (respondente) =>
  Array.from(
    tf.tidy(() => encodeRespondente(respondente, context, { periodo: "respostas1" }).dataSync())
  );

const client = await conectar();

await prepararBanco(client, {
  dimensaoPergunta: context.dimPergunta,
  dimensaoRespondente: context.dimRespondente
});

await gravarPerguntas(
  client,
  perguntas.map((p) => ({ id: p.id, meta: p, vetor: vetorPergunta(p) }))
);

await gravarRespondentes(
  client,
  respondentes.map((r) => ({
    id: r.id,
    meta: { papel: r.papel, nivel: r.nivel, idade: r.idade },
    vetor: vetorRespondente(r)
  }))
);

console.log(`banco carregado: ${perguntas.length} perguntas e ${respondentes.length} respondentes`);

let validasCompleto = 0;
let dimensoesCompleto = 0;

for (const respondente of teste) {
  const respondeu = new Set(respondente.respostas2 ?? []);
  const scores = pontuarPerguntas(model, context, respondente);

  const top = context.perguntas
    .map((p, i) => ({ id: p.id, score: scores[i] }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);

  validasCompleto += top.filter((x) => respondeu.has(x.id)).length;
  dimensoesCompleto += new Set(top.map((x) => porId.get(x.id).dimensao)).size;
}

console.log(
  `base completa: ${(validasCompleto / teste.length).toFixed(2)} respostas validas no top ${k} | ${(dimensoesCompleto / teste.length).toFixed(1)} dimensoes cobertas | ${context.perguntas.length} predicts por pessoa`
);

const limites = [8, 10, 12, 20, 30, 54];

console.log("\nlimite  validas@8  dimensoes  predict/pessoa  candidatas/pessoa");

for (const limite of limites) {
  let validas = 0;
  let dimensoes = 0;
  let predicts = 0;
  let candidatasTotal = 0;
  let pessoas = 0;

  for (const respondente of teste) {
    const vetorAlvo = vetorRespondente(respondente);
    const vetorConsulta = vetorAlvo.slice(context.dimPerfil);

    const candidatas = await perguntasProximas(client, vetorConsulta, {
      limite,
      papel: respondente.papel,
      nivel: respondente.nivel
    });

    if (candidatas.length === 0) continue;

    const linhas = candidatas.map((c) => [...vetorAlvo, ...vetorPergunta(c.meta)]);
    const xs = tf.tensor2d(linhas, [linhas.length, context.dimRespondente + context.dimPergunta]);
    const saida = model.predict(xs);
    const scores = Array.from(saida.dataSync());

    xs.dispose();
    saida.dispose();

    const top = candidatas
      .map((c, i) => ({ id: c.id, score: scores[i] }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);

    const respondeu = new Set(respondente.respostas2 ?? []);

    validas += top.filter((x) => respondeu.has(x.id)).length;
    dimensoes += new Set(top.map((x) => porId.get(x.id).dimensao)).size;
    predicts += candidatas.length;
    candidatasTotal += candidatas.length;
    pessoas += 1;
  }

  console.log(
    `${String(limite).padStart(6)}  ${(validas / pessoas).toFixed(2).padStart(9)}  ${(dimensoes / pessoas).toFixed(1).padStart(9)}  ${(predicts / pessoas).toFixed(1).padStart(14)}  ${(candidatasTotal / pessoas).toFixed(1).padStart(16)}`
  );
}

await fechar(client);