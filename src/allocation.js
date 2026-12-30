export function contarElegiveis(context, respondentes) {
  const contagem = Object.fromEntries(context.perguntas.map((p) => [p.id, 0]));

  for (const respondente of respondentes) {
    for (const pergunta of context.perguntas) {
      if (compativel(respondente, pergunta)) contagem[pergunta.id] += 1;
    }
  }

  return contagem;
}

function compativel(respondente, pergunta) {
  return (
    pergunta.publico.includes(respondente.papel) && pergunta.niveis.includes(respondente.nivel)
  );
}

export function alocarPerguntas(
  context,
  respondentes,
  pontuarTodas,
  {
    k = 8,
    maxPorDimensao = 2,
    cota = 4,
    minPorDimensao = 1,
    exigirCompatibilidade = false
  } = {}
) {
  const alvoDe = (id) => (typeof cota === "function" ? cota(id) : cota);

  const contagem = Object.fromEntries(context.perguntas.map((p) => [p.id, 0]));
  const alocacao = {};
  let somaScores = 0;
  let vagas = 0;

  for (const respondente of respondentes) {
    const scores = pontuarTodas(respondente);
    const scorePorId = Object.fromEntries(context.perguntas.map((p, i) => [p.id, scores[i]]));

    const pontuadas = context.perguntas
      .map((pergunta, i) => ({ pergunta, score: scores[i] }))
      .filter((x) => !exigirCompatibilidade || compativel(respondente, x.pergunta))
      .sort((a, b) => b.score - a.score);

    const escolhidas = [];
    const porDimensao = {};

    const cabe = (pergunta) => (porDimensao[pergunta.dimensao] ?? 0) < maxPorDimensao;

    const escolher = (pergunta) => {
      escolhidas.push(pergunta.id);
      porDimensao[pergunta.dimensao] = (porDimensao[pergunta.dimensao] ?? 0) + 1;
      contagem[pergunta.id] += 1;
    };

    for (const dimensao of context.dimensoes) {
      if ((porDimensao[dimensao] ?? 0) >= minPorDimensao) continue;
      if (escolhidas.length >= k) break;

      const candidatas = pontuadas.filter(
        (x) => x.pergunta.dimensao === dimensao && !escolhidas.includes(x.pergunta.id)
      );
      if (candidatas.length === 0) continue;

      const abaixoDoAlvo = candidatas.find((x) => contagem[x.pergunta.id] < alvoDe(x.pergunta.id));
      escolher((abaixoDoAlvo ?? candidatas[0]).pergunta);
    }

    for (const { pergunta } of pontuadas) {
      if (escolhidas.length >= k) break;
      if (escolhidas.includes(pergunta.id)) continue;
      if (contagem[pergunta.id] >= alvoDe(pergunta.id)) continue;
      if (!cabe(pergunta)) continue;
      escolher(pergunta);
    }

    for (const { pergunta } of pontuadas) {
      if (escolhidas.length >= k) break;
      if (escolhidas.includes(pergunta.id)) continue;
      if (!cabe(pergunta)) continue;
      escolher(pergunta);
    }

    for (const id of escolhidas) somaScores += scorePorId[id];
    vagas += escolhidas.length;

    alocacao[respondente.id] = escolhidas;
  }

  const alvos = Object.fromEntries(context.perguntas.map((p) => [p.id, alvoDe(p.id)]));
  const cobertas = Object.entries(alvos).filter(([id, alvo]) => contagem[id] >= alvo).length;

  const coberturaPorDimensao = Object.fromEntries(
    context.dimensoes.map((dimensao) => [
      dimensao,
      context.perguntas
        .filter((p) => p.dimensao === dimensao)
        .reduce((total, p) => total + contagem[p.id], 0)
    ])
  );

  return {
    alocacao,
    contagem,
    alvos,
    cobertas,
    totalPerguntas: context.perguntas.length,
    taxaEsperada: vagas ? somaScores / vagas : 0,
    coberturaPorDimensao
  };
}