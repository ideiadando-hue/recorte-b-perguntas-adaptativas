import { readFileSync } from "node:fs";
import { makeContext } from "./context.js";
import { dividirRespondentes, montarPares } from "./dataset.js";
import { criarModelo, treinarModelo, pontuarPerguntas } from "./model.js";
import { alocarPerguntas, contarElegiveis } from "./allocation.js";
import { calcularPopularidade, taxaForaDeContexto } from "./metrics.js";

const k = 8;
const epochs = 20;

const perguntas = JSON.parse(readFileSync("data/perguntas.json", "utf8"));
const respondentes = JSON.parse(readFileSync("data/respondentes.json", "utf8"));
const context = makeContext(perguntas, respondentes);

const { treino, teste } = dividirRespondentes(respondentes, 0.2);
const trainData = montarPares(treino, context);

const model = criarModelo(trainData.dimensao);
await treinarModelo(model, trainData, { epochs, batchSize: 32 });

const popularidade = calcularPopularidade(context, treino);
const elegiveis = contarElegiveis(context, teste);

const scoresPorPessoa = new Map();
for (const respondente of teste) {
  scoresPorPessoa.set(respondente.id, pontuarPerguntas(model, context, respondente));
}

const scorePorId = (respondente) =>
  Object.fromEntries(
    context.perguntas.map((p, i) => [p.id, scoresPorPessoa.get(respondente.id)[i]])
  );

const vetorPopularidade = context.perguntas.map((p) => popularidade[p.id] ?? 0);

function resumir(alocacaoMapa) {
  let prevista = 0;
  let realizada = 0;

  for (const respondente of teste) {
    const ids = alocacaoMapa[respondente.id] ?? [];
    if (ids.length === 0) continue;

    const porId = scorePorId(respondente);
    const respondeu = new Set(respondente.respostas2 ?? []);

    prevista += ids.reduce((t, id) => t + porId[id], 0) / ids.length;
    realizada += ids.reduce((t, id) => t + (respondeu.has(id) ? 1 : 0), 0) / ids.length;
  }

  return {
    prevista: prevista / teste.length,
    realizada: realizada / teste.length,
    fora: taxaForaDeContexto(context, teste, alocacaoMapa)
  };
}

function imprimir(nome, alocacao) {
  const resultado = resumir(alocacao.alocacao ?? alocacao);
  const contagens = Object.values(alocacao.contagem ?? {}).sort((a, b) => a - b);
  const menor = contagens.length ? contagens[0] : 0;
  const mediana = contagens.length ? contagens[Math.floor(contagens.length / 2)] : 0;

  console.log(
    `${nome.padEnd(42)} prevista ${(resultado.prevista * 100).toFixed(1)}%  realizada ${(resultado.realizada * 100).toFixed(1)}%  fora ${(resultado.fora * 100).toFixed(1)}%  menor ${menor}  mediana ${mediana}`
  );
}

const topPopular = [...context.perguntas]
  .sort((a, b) => (popularidade[b.id] ?? 0) - (popularidade[a.id] ?? 0))
  .slice(0, k)
  .map((p) => p.id);

const umPorDimensao = context.dimensoes.map(
  (dimensao) =>
    context.perguntas
      .filter((p) => p.dimensao === dimensao)
      .sort((a, b) => (popularidade[b.id] ?? 0) - (popularidade[a.id] ?? 0))[0].id
);

const extras = [...context.perguntas]
  .sort((a, b) => (popularidade[b.id] ?? 0) - (popularidade[a.id] ?? 0))
  .map((p) => p.id)
  .filter((id) => !umPorDimensao.includes(id))
  .slice(0, k - umPorDimensao.length);

console.log("\nfixos comparados [8 perguntas para todo mundo]");
imprimir("fixo: top 8 popular", Object.fromEntries(teste.map((r) => [r.id, topPopular])));
imprimir(
  "fixo: 1 por dimensao + extras",
  Object.fromEntries(teste.map((r) => [r.id, [...umPorDimensao, ...extras]]))
);

console.log("\nsem filtro de compatibilidade");
for (const cota of [0, 8, 12, 20]) {
  imprimir(
    `cota ${cota}`,
    alocarPerguntas(context, teste, (r) => scoresPorPessoa.get(r.id), {
      k,
      maxPorDimensao: 2,
      cota,
      minPorDimensao: 1
    })
  );
}

console.log("\ncom filtro de compatibilidade, cota proporcional aos elegiveis");
for (const fracao of [0, 0.08, 0.15, 0.25]) {
  const cota = (id) => Math.max(1, Math.round(elegiveis[id] * fracao));

  imprimir(
    `cota ${(fracao * 100).toFixed(0)}% - ordenacao do modelo`,
    alocarPerguntas(context, teste, (r) => scoresPorPessoa.get(r.id), {
      k,
      maxPorDimensao: 2,
      cota,
      minPorDimensao: 1,
      exigirCompatibilidade: true
    })
  );
}

imprimir(
  "cota 15% - ordenacao por popularidade",
  alocarPerguntas(context, teste, () => vetorPopularidade, {
    k,
    maxPorDimensao: 2,
    cota: (id) => Math.max(1, Math.round(elegiveis[id] * 0.15)),
    minPorDimensao: 1,
    exigirCompatibilidade: true
  })
);