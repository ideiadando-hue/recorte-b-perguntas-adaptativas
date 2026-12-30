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

const perguntas = JSON.parse(readFileSync("data/perguntas.json", "utf8"));
const respondentes = JSON.parse(readFileSync("data/respondentes.json", "utf8"));
const context = makeContext(perguntas, respondentes);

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

const alvo = teste[0];
const vetorAlvo = vetorRespondente(alvo);

const vetorConsulta = vetorAlvo.slice(context.dimPerfil);
const historicoVazio = vetorConsulta.every((v) => v === 0);

console.log(`\nconsulta para ${alvo.id} [${alvo.papel} ${alvo.nivel}] - historico vazio: ${historicoVazio}`);

const candidatas = await perguntasProximas(client, vetorConsulta, {
  limite: 20,
  papel: alvo.papel,
  nivel: alvo.nivel
});

console.log(`candidatas retornadas pelo banco: ${candidatas.length}`);

const scoresCompletos = pontuarPerguntas(model, context, alvo);

const linhas = candidatas.map((c) => [...vetorAlvo, ...vetorPergunta(c.meta)]);
const xs = tf.tensor2d(linhas, [linhas.length, context.dimRespondente + context.dimPergunta]);
const saida = model.predict(xs);
const scoresCandidatas = Array.from(saida.dataSync());

xs.dispose();
saida.dispose();

const rankingDb = candidatas
  .map((c, i) => ({
    id: c.id,
    score: scoresCandidatas[i],
    similaridade: Number(c.similaridade)
  }))
  .sort((a, b) => b.score - a.score);

const respondeu = new Set(alvo.respostas2 ?? []);

console.log("\ntop 8 do banco [cosseno] depois do predict");
for (const item of rankingDb.slice(0, 8)) {
  const pergunta = perguntas.find((p) => p.id === item.id);
  const marca = respondeu.has(item.id) ? "respondeu" : "";

  console.log(
    `  ${item.id} ${pergunta.dimensao.padEnd(11)} ${pergunta.formato.padEnd(8)} similaridade ${item.similaridade.toFixed(3)} score ${item.score.toFixed(3)} ${marca}`
  );
}

const rankingCompleto = context.perguntas
  .map((p, i) => ({ id: p.id, score: scoresCompletos[i] }))
  .sort((a, b) => b.score - a.score);

const acertosDb = rankingDb.slice(0, 8).filter((x) => respondeu.has(x.id)).length;
const acertosCompleto = rankingCompleto.slice(0, 8).filter((x) => respondeu.has(x.id)).length;

console.log(`\nacertos no top 8: banco ${acertosDb} de 8 | base completa ${acertosCompleto} de 8`);

await fechar(client);