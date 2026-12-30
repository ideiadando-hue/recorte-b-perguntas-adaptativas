import * as tf from "@tensorflow/tfjs";
import { encodePergunta, encodeRespondente } from "./encode.js";

function seededShuffle(array, seed = 7) {
  const copia = [...array];
  let a = seed >>> 0;

  const rand = () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  for (let i = copia.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [copia[i], copia[j]] = [copia[j], copia[i]];
  }

  return copia;
}

export function dividirRespondentes(respondentes, taxaTeste = 0.2) {
  const embaralhados = seededShuffle(respondentes, 7);
  const corte = Math.round(embaralhados.length * (1 - taxaTeste));

  return {
    treino: embaralhados.slice(0, corte),
    teste: embaralhados.slice(corte)
  };
}

function vetorDoRespondente(respondente, context) {
  return tf.tidy(() =>
    Array.from(
      encodeRespondente(respondente, context, { periodo: "respostas1" }).dataSync()
    )
  );
}

function vetorDaPergunta(pergunta, context) {
  return tf.tidy(() => Array.from(encodePergunta(pergunta, context).dataSync()));
}

export function montarPares(
  respondentes,
  context,
  periodoRotulo = "respostas2",
  { transformarRespondente } = {}
) {
  const linhas = [];
  const rotulos = [];

  for (const respondente of respondentes) {
    let vetorRespondente = vetorDoRespondente(respondente, context);
    if (transformarRespondente) vetorRespondente = transformarRespondente(vetorRespondente);

    const respondeu = new Set(respondente[periodoRotulo] ?? []);

    for (const pergunta of context.perguntas) {
      const vetorPergunta = vetorDaPergunta(pergunta, context);
      linhas.push([...vetorRespondente, ...vetorPergunta]);
      rotulos.push(respondeu.has(pergunta.id) ? 1 : 0);
    }
  }

  const dimensao = context.dimRespondente + context.dimPergunta;

  return {
    xs: tf.tensor2d(linhas, [linhas.length, dimensao]),
    ys: tf.tensor2d(rotulos, [rotulos.length, 1]),
    total: linhas.length,
    dimensao
  };
}