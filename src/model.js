import * as tf from "@tensorflow/tfjs";
import { encodePergunta, encodeRespondente } from "./encode.js";

export function criarModelo(dimensaoEntrada) {
  const model = tf.sequential();

  model.add(tf.layers.dense({ inputShape: [dimensaoEntrada], units: 128, activation: "relu" }));
  model.add(tf.layers.dense({ units: 64, activation: "relu" }));
  model.add(tf.layers.dense({ units: 32, activation: "relu" }));
  model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));

  model.compile({
    optimizer: tf.train.adam(0.01),
    loss: "binaryCrossentropy",
    metrics: ["accuracy"]
  });

  return model;
}

export async function treinarModelo(model, trainData, { epochs = 30, batchSize = 32 } = {}) {
  const historico = [];

  await model.fit(trainData.xs, trainData.ys, {
    epochs,
    batchSize,
    shuffle: true,
    verbose: 0,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        historico.push({ epoch: epoch + 1, loss: logs.loss, acc: logs.acc });

        if (epoch === 0 || (epoch + 1) % 5 === 0) {
          console.log(
            `epoch ${epoch + 1} - loss ${logs.loss.toFixed(4)} - acc ${(logs.acc * 100).toFixed(1)}%`
          );
        }
      }
    }
  });

  return historico;
}

export function pontuarPerguntas(model, context, respondente, periodoHistorico = "respostas1") {
  const vetorRespondente = tf.tidy(() =>
    Array.from(
      encodeRespondente(respondente, context, { periodo: periodoHistorico }).dataSync()
    )
  );

  const linhas = context.perguntas.map((pergunta) => {
    const vetorPergunta = tf.tidy(() => Array.from(encodePergunta(pergunta, context).dataSync()));
    return [...vetorRespondente, ...vetorPergunta];
  });

  const xs = tf.tensor2d(linhas, [linhas.length, context.dimRespondente + context.dimPergunta]);
  const saida = model.predict(xs);
  const scores = Array.from(saida.dataSync());

  xs.dispose();
  saida.dispose();

  return scores;
}