import * as tf from "@tensorflow/tfjs";
import { normalize } from "./context.js";
import { WEIGHTS } from "./weights.js";

function oneHotPonderado(posicao, tamanho, peso) {
  return tf.oneHot(posicao, tamanho, 1, 0, "float32").mul(peso);
}

export function encodePergunta(pergunta, context) {
  const tempo = tf.tensor1d([
    normalize(pergunta.tempoEstimado, context.minTempo, context.maxTempo) * WEIGHTS.tempo
  ]);

  const idadeMedia =
    context.idadeMediaPorPergunta[pergunta.id] ?? (context.minIdade + context.maxIdade) / 2;

  const idade = tf.tensor1d([
    normalize(idadeMedia, context.minIdade, context.maxIdade) * WEIGHTS.idade
  ]);

  const dimensao = oneHotPonderado(
    context.dimensaoIndex[pergunta.dimensao],
    context.dimensoes.length,
    WEIGHTS.dimensao
  );

  const formato = oneHotPonderado(
    context.formatoIndex[pergunta.formato],
    context.formatos.length,
    WEIGHTS.formato
  );

  return tf.concat1d([tempo, idade, dimensao, formato]);
}

export function encodeRespondente(respondente, context, { periodo = "respostas1" } = {}) {
  const perfil = tf.concat1d([
    tf.tensor1d([
      normalize(respondente.idade, context.minIdade, context.maxIdade) * WEIGHTS.idade
    ]),
    oneHotPonderado(context.nivelIndex[respondente.nivel], context.niveis.length, WEIGHTS.nivel),
    oneHotPonderado(context.papelIndex[respondente.papel], context.papeis.length, WEIGHTS.papel)
  ]);

  const respondidas = respondente[periodo] ?? [];
  const porId = new Map(context.perguntas.map((p) => [p.id, p]));

  const vetores = respondidas
    .filter((id) => porId.has(id))
    .map((id) => encodePergunta(porId.get(id), context));

  const historico =
    vetores.length > 0 ? tf.stack(vetores).mean(0) : tf.zeros([context.dimPergunta]);

  return tf.concat1d([perfil, historico]).reshape([1, context.dimRespondente]);
}