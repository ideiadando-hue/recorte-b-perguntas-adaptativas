import { readFileSync } from "node:fs";
import { makeContext } from "./context.js";
import { dividirRespondentes, montarPares } from "./dataset.js";
import { criarModelo, treinarModelo, pontuarPerguntas } from "./model.js";
import { alocarPerguntas, contarElegiveis } from "./allocation.js";
import { calcularPopularidade, avaliarRanking, taxaForaDeContexto } from "./metrics.js";

const perguntas = JSON.parse(readFileSync("data/perguntas.json", "utf8"));
const respondentes = JSON.parse(readFileSync("data/respondentes.json", "utf8"));
const context = makeContext(perguntas, respondentes);

const { treino, teste } = dividirRespondentes(respondentes, 0.2);

const trainData = montarPares(treino, context);
const testData = montarPares(teste, context);

const epochs = 20;
const k = 8;
const fracaoCobertura = 0.15;

const model = criarModelo(trainData.dimensao);
await treinarModelo(model, trainData, { epochs, batchSize: 32 });

const avaliacao = model.evaluate(testData.xs, testData.ys);
const [lossTeste, accTeste] = await Promise.all([avaliacao[0].data(), avaliacao[1].data()]);

const taxaPositiva =
  treino.reduce((t, r) => t + r.respostas2.length, 0) / (treino.length * perguntas.length);

console.log(`\nteste - loss ${lossTeste[0].toFixed(4)} - acuracia ${(accTeste[0] * 100).toFixed(1)}%`);
console.log(`baseline "nao respondeu sempre" - ${((1 - taxaPositiva) * 100).toFixed(1)}%`);

const popularidade = calcularPopularidade(context, treino);

const ranking = avaliarRanking(model, context, teste, { k, popularidade });

console.log(`\nranking [k = ${k}]`);
console.log(`  AUC .............. ${ranking.auc.toFixed(3)}`);
console.log(`  hits modelo ...... ${ranking.hitsModelo.toFixed(2)} de ${k}`);
console.log(`  hits popularidade  ${ranking.hitsPopularidade.toFixed(2)} de ${k}`);
console.log(`  hits cosseno ..... ${ranking.hitsCosseno.toFixed(2)} de ${k}`);
console.log(`  hits aleatorio ... ${ranking.hitsAleatorio.toFixed(2)} de ${k}`);

const elegiveis = contarElegiveis(context, teste);
const cotaProporcional = (id) => Math.max(1, Math.round(elegiveis[id] * fracaoCobertura));

const alocacao = alocarPerguntas(
  context,
  teste,
  (respondente) => pontuarPerguntas(model, context, respondente),
  {
    k,
    maxPorDimensao: 2,
    cota: cotaProporcional,
    minPorDimensao: 1,
    exigirCompatibilidade: true
  }
);

const contagens = Object.values(alocacao.contagem);

console.log(
  `\nalocacao [k = ${k}, filtro de compatibilidade, cota ${fracaoCobertura * 100}% dos elegiveis]`
);
console.log(`  perguntas na cota ........... ${alocacao.cobertas} de ${alocacao.totalPerguntas}`);
console.log(`  menor e maior contagem ...... ${Math.min(...contagens)} e ${Math.max(...contagens)}`);

console.log("\ncobertura por dimensao:");
for (const [dimensao, total] of Object.entries(alocacao.coberturaPorDimensao)) {
  console.log(`  ${dimensao.padEnd(12)} ${total} respostas`);
}

let somaProbabilidade = 0;
let somaAcertos = 0;

for (const respondente of teste) {
  const scores = pontuarPerguntas(model, context, respondente);
  const porId = Object.fromEntries(context.perguntas.map((p, i) => [p.id, scores[i]]));
  const respondeu = new Set(respondente.respostas2 ?? []);
  const ids = alocacao.alocacao[respondente.id];

  somaProbabilidade += ids.reduce((t, id) => t + porId[id], 0) / ids.length;
  somaAcertos += ids.reduce((t, id) => t + (respondeu.has(id) ? 1 : 0), 0) / ids.length;
}

console.log(
  `  probabilidade prevista ...... ${((somaProbabilidade / teste.length) * 100).toFixed(1)}%`
);
console.log(`  taxa realizada ............. ${((somaAcertos / teste.length) * 100).toFixed(1)}%`);

const topPopular = [...context.perguntas]
  .sort((a, b) => (popularidade[b.id] ?? 0) - (popularidade[a.id] ?? 0))
  .slice(0, k)
  .map((p) => p.id);

const fixo = Object.fromEntries(teste.map((r) => [r.id, topPopular]));

console.log(`\nfora de contexto`);
console.log(`  questionario fixo ....... ${(taxaForaDeContexto(context, teste, fixo) * 100).toFixed(1)}%`);
console.log(
  `  alocacao adaptativa .... ${(taxaForaDeContexto(context, teste, alocacao.alocacao) * 100).toFixed(1)}%`
);

const primeira = alocacao.alocacao[teste[0].id];
console.log(`\nquestionario de ${teste[0].id} [${teste[0].papel} ${teste[0].nivel}]`);
for (const id of primeira) {
  const pergunta = perguntas.find((p) => p.id === id);
  console.log(`  ${pergunta.id} ${pergunta.dimensao} ${pergunta.formato}`);
}