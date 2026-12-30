import * as tf from "@tensorflow/tfjs";
import { encodePergunta, encodeRespondente } from "./encode.js";
import { pontuarPerguntas } from "./model.js";
import { contextoCompativel } from "./generateData.js";

export function calcularAuc(itens) {
  let positivos = 0;
  let negativos = 0;
  let soma = 0;

  for (let i = 0; i < itens.length; i += 1) {
    for (let j = i + 1; j < itens.length; j += 1) {
      const a = itens[i];
      const b = itens[j];

      if (a.label === b.label) continue;

      const pos = a.label === 1 ? a : b;
      const neg = a.label === 1 ? b : a;

      if (pos.score > neg.score) soma += 1;
      else if (pos.score === neg.score) soma += 0.5;
    }
  }

  for (const item of itens) {
    if (item.label === 1) positivos += 1;
    else negativos += 1;
  }

  if (positivos === 0 || negativos === 0) return 0.5;

  return soma / (positivos * negativos);
}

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

export function calcularPopularidade(context, respondentesTreino, periodo = "respostas2") {
  const contagem = Object.fromEntries(context.perguntas.map((p) => [p.id, 0]));

  for (const respondente of respondentesTreino) {
    for (const id of respondente[periodo] ?? []) contagem[id] += 1;
  }

  return contagem;
}

export function taxaForaDeContexto(context, respondentes, alocacao) {
  const porId = new Map(context.perguntas.map((p) => [p.id, p]));

  let total = 0;
  let fora = 0;

  for (const respondente of respondentes) {
    for (const id of alocacao[respondente.id] ?? []) {
      const pergunta = porId.get(id);
      if (!pergunta) continue;

      total += 1;
      if (!contextoCompativel(respondente, pergunta)) fora += 1;
    }
  }

  return total ? fora / total : 0;
}

export function avaliarRanking(
  model,
  context,
  respondentes,
  { k = 8, periodo = "respostas2", popularidade = {} } = {}
) {
  const aucs = [];
  const hits = { modelo: [], popularidade: [], cosseno: [], aleatorio: [] };
  let semente = 11;

  const topPopular = [...context.perguntas]
    .sort((a, b) => (popularidade[b.id] ?? 0) - (popularidade[a.id] ?? 0))
    .slice(0, k)
    .map((p) => p.id);

  const vetoresPergunta = context.perguntas.map((p) =>
    Array.from(tf.tidy(() => encodePergunta(p, context)).dataSync())
  );

  for (const respondente of respondentes) {
    const respondeu = new Set(respondente[periodo] ?? []);
    const scores = pontuarPerguntas(model, context, respondente);

    const historico = Array.from(
      encodeRespondente(respondente, context, { periodo: "respostas1" }).dataSync()
    ).slice(context.dimRespondente - context.dimPergunta);

    const cossenos = context.perguntas.map((p, i) => ({
      id: p.id,
      score: cosseno(historico, vetoresPergunta[i])
    }));

    const itens = context.perguntas.map((p, i) => ({
      score: scores[i],
      label: respondeu.has(p.id) ? 1 : 0
    }));

    aucs.push(calcularAuc(itens));

    const contar = (lista) => lista.reduce((t, id) => t + (respondeu.has(id) ? 1 : 0), 0);

    const rankingModelo = context.perguntas
      .map((p, i) => ({ id: p.id, score: scores[i] }))
      .sort((a, b) => b.score - a.score);

    hits.modelo.push(contar(rankingModelo.slice(0, k).map((x) => x.id)));
    hits.popularidade.push(contar(topPopular));
    hits.cosseno.push(
      contar([...cossenos].sort((a, b) => b.score - a.score).slice(0, k).map((x) => x.id))
    );

    const embaralhadas = context.perguntas.map((p) => p.id);
    for (let i = embaralhadas.length - 1; i > 0; i -= 1) {
      semente = (semente * 1103515245 + 12345) & 0x7fffffff;
      const j = semente % (i + 1);
      [embaralhadas[i], embaralhadas[j]] = [embaralhadas[j], embaralhadas[i]];
    }

    hits.aleatorio.push(contar(embaralhadas.slice(0, k)));
  }

  const media = (lista) => lista.reduce((a, b) => a + b, 0) / lista.length;

  return {
    auc: media(aucs),
    hitsModelo: media(hits.modelo),
    hitsPopularidade: media(hits.popularidade),
    hitsCosseno: media(hits.cosseno),
    hitsAleatorio: media(hits.aleatorio)
  };
}