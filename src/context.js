export function normalize(valor, min, max) {
  if (max === min) return 1;
  return (valor - min) / (max - min);
}

export function makeContext(perguntas, respondentes) {
  const idades = respondentes.map((r) => r.idade);
  const tempos = perguntas.map((p) => p.tempoEstimado);

  const minIdade = Math.min(...idades);
  const maxIdade = Math.max(...idades);
  const minTempo = Math.min(...tempos);
  const maxTempo = Math.max(...tempos);

  const dimensoes = [...new Set(perguntas.map((p) => p.dimensao))];
  const formatos = [...new Set(perguntas.map((p) => p.formato))];
  const niveis = [...new Set(respondentes.map((r) => r.nivel))];
  const papeis = [...new Set(respondentes.map((r) => r.papel))];

  const dimensaoIndex = Object.fromEntries(dimensoes.map((d, i) => [d, i]));
  const formatoIndex = Object.fromEntries(formatos.map((f, i) => [f, i]));
  const nivelIndex = Object.fromEntries(niveis.map((n, i) => [n, i]));
  const papelIndex = Object.fromEntries(papeis.map((p, i) => [p, i]));

  const idadeMediaGeral = (minIdade + maxIdade) / 2;

  const somaIdades = {};
  const contagem = {};
  for (const respondente of respondentes) {
    for (const id of respondente.respostas1) {
      somaIdades[id] = (somaIdades[id] ?? 0) + respondente.idade;
      contagem[id] = (contagem[id] ?? 0) + 1;
    }
  }

  const idadeMediaPorPergunta = Object.fromEntries(
    perguntas.map((p) => [
      p.id,
      contagem[p.id] ? somaIdades[p.id] / contagem[p.id] : idadeMediaGeral
    ])
  );

  const dimPergunta = 2 + dimensoes.length + formatos.length;
  const dimPerfil = 1 + niveis.length + papeis.length;

  return {
    perguntas,
    respondentes,
    minIdade,
    maxIdade,
    minTempo,
    maxTempo,
    dimensoes,
    formatos,
    niveis,
    papeis,
    dimensaoIndex,
    formatoIndex,
    nivelIndex,
    papelIndex,
    idadeMediaPorPergunta,
    dimPergunta,
    dimPerfil,
    dimRespondente: dimPerfil + dimPergunta
  };
}