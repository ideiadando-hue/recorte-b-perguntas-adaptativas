import { readFileSync } from "node:fs";
import * as tf from "@tensorflow/tfjs";
import { makeContext } from "./context.js";
import { dividirRespondentes, montarPares } from "./dataset.js";
import { criarModelo, treinarModelo } from "./model.js";
import { calcularAuc, calcularPopularidade } from "./metrics.js";
import { encodePergunta, encodeRespondente } from "./encode.js";

const k = 8;
const perguntas = JSON.parse(readFileSync("data/perguntas.json", "utf8"));
const respondentes = JSON.parse(readFileSync("data/respondentes.json", "utf8"));
const context = makeContext(perguntas, respondentes);
const { treino, teste } = dividirRespondentes(respondentes, 0.2);
const popularidade = calcularPopularidade(context, treino);

const zerarHistorico = (v) => [
  ...v.slice(0, context.dimPerfil),
  ...new Array(context.dimPergunta).fill(0)
];

const trainFrio = montarPares(treino, context, "respostas2", {
  transformarRespondente: zerarHistorico
});

const modelFrio = criarModelo(trainFrio.dimensao);
await treinarModelo(modelFrio, trainFrio, { epochs: 20, batchSize: 32 });

const vetoresPerguntas = context.perguntas.map((p) =>
  Array.from(tf.tidy(() => encodePergunta(p, context)).dataSync())
);

function scoreFrio(respondente) {
  const vetor = zerarHistorico(
    Array.from(
      tf.tidy(() => encodeRespondente(respondente, context, { periodo: "respostas1" }).dataSync())
    )
  );

  const linhas = context.perguntas.map((p, i) => [...vetor, ...vetoresPerguntas[i]]);
  const xs = tf.tensor2d(linhas, [linhas.length, context.dimRespondente + context.dimPergunta]);
  const saida = modelFrio.predict(xs);
  const scores = Array.from(saida.dataSync());

  xs.dispose();
  saida.dispose();

  return scores;
}

const topPopular = [...context.perguntas]
  .sort((a, b) => (popularidade[b.id] ?? 0) - (popularidade[a.id] ?? 0))
  .slice(0, k)
  .map((p) => p.id);

const aucs = [];
const hitsPerfil = [];
const hitsPopular = [];

for (const respondente of teste) {
  const respondeu = new Set(respondente.respostas2 ?? []);
  const scores = scoreFrio(respondente);

  aucs.push(
    calcularAuc(
      context.perguntas.map((p, i) => ({
        score: scores[i],
        label: respondeu.has(p.id) ? 1 : 0
      }))
    )
  );

  const top = context.perguntas
    .map((p, i) => ({ id: p.id, score: scores[i] }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);

  hitsPerfil.push(top.reduce((t, x) => t + (respondeu.has(x.id) ? 1 : 0), 0));
  hitsPopular.push(topPopular.reduce((t, id) => t + (respondeu.has(id) ? 1 : 0), 0));
}

const media = (l) => l.reduce((a, b) => a + b, 0) / l.length;

console.log("\nsomente o perfil, sem historico [simula quem nunca respondeu]");
console.log(`  AUC .............. ${media(aucs).toFixed(3)}`);
console.log(`  hits perfil ...... ${media(hitsPerfil).toFixed(2)} de ${k}`);
console.log(`  hits popularidade  ${media(hitsPopular).toFixed(2)} de ${k}`);