import { writeFileSync, mkdirSync } from "node:fs";
import { pathToFileURL } from "node:url";

export const DIMENSOES = ["Engajamento", "Lideranca", "Clima", "Ferramentas", "Crescimento", "Produto"];
export const FORMATOS = ["escala", "multipla", "aberta"];
export const NIVEIS = ["junior", "pleno", "senior"];
export const PAPEIS = [
  "agile_coach",
  "tribe_tech_leader",
  "cluster",
  "group_product_manager",
  "service_manager",
  "analista_de_dados",
  "analista_de_produtos",
  "analista_de_servicos",
  "desenvolvedor",
  "arquiteto"
];

const TODOS_PAPEIS = [...PAPEIS];
const TODOS_NIVEIS = [...NIVEIS];

const PAPEIS_LIDERANCA = [
  "agile_coach",
  "tribe_tech_leader",
  "cluster",
  "group_product_manager",
  "service_manager"
];

const PAPEIS_TECNICOS = [
  "desenvolvedor",
  "arquiteto",
  "tribe_tech_leader",
  "analista_de_dados",
  "analista_de_produtos",
  "analista_de_servicos"
];

const PAPEIS_PRODUTO = [
  "group_product_manager",
  "analista_de_produtos",
  "tribe_tech_leader",
  "cluster"
];

const BANCO = {
  Engajamento: [
    { texto: "Eu recomendaria esta empresa para um amigo", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS },
    { texto: "Sinto orgulho de trabalhar aqui", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS },
    { texto: "Meu trabalho tem um proposito claro", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS }
  ],
  Lideranca: [
    { texto: "Meu lider direto me da apoio quando preciso", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS },
    { texto: "Recebo retorno claro sobre o meu trabalho", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS },
    { texto: "As decisoes da lideranca sao transparentes", publico: PAPEIS_LIDERANCA, niveis: ["pleno", "senior"] }
  ],
  Clima: [
    { texto: "Consigo ser eu mesmo no ambiente de trabalho", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS },
    { texto: "Meu time colabora entre si", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS },
    { texto: "O ambiente respeita o meu ritmo", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS }
  ],
  Ferramentas: [
    { texto: "Tenho as ferramentas que preciso para trabalhar", publico: PAPEIS_TECNICOS, niveis: TODOS_NIVEIS },
    { texto: "Os sistemas que uso funcionam bem", publico: PAPEIS_TECNICOS, niveis: TODOS_NIVEIS },
    { texto: "Meu computador atende ao trabalho que faco", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS }
  ],
  Crescimento: [
    { texto: "Vejo um caminho de crescimento aqui", publico: TODOS_PAPEIS, niveis: ["junior", "pleno"] },
    { texto: "Recebo oportunidades de aprender", publico: TODOS_PAPEIS, niveis: TODOS_NIVEIS },
    { texto: "Meu plano de carreira esta claro", publico: TODOS_PAPEIS, niveis: ["junior", "pleno"] }
  ],
  Produto: [
    { texto: "As entregas de produto resolvem o problema do cliente", publico: PAPEIS_PRODUTO, niveis: TODOS_NIVEIS },
    { texto: "O roadmap e claro para quem executa", publico: PAPEIS_PRODUTO, niveis: TODOS_NIVEIS },
    { texto: "As metricas de produto sao acompanhadas de perto", publico: PAPEIS_PRODUTO, niveis: TODOS_NIVEIS }
  ]
};

const CUSTO_POR_FORMATO = { escala: [8, 20], multipla: [15, 35], aberta: [45, 120] };

function rngFactory(seed) {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export function contextoCompativel(respondente, pergunta) {
  return pergunta.publico.includes(respondente.papel) && pergunta.niveis.includes(respondente.nivel);
}

export function gerarPerguntas(rng) {
  const perguntas = [];
  let numero = 1;

  for (const dimensao of DIMENSOES) {
    for (const formato of FORMATOS) {
      for (const item of BANCO[dimensao]) {
        const [min, max] = CUSTO_POR_FORMATO[formato];
        perguntas.push({
          id: `P${String(numero).padStart(3, "0")}`,
          texto: item.texto,
          dimensao,
          formato,
          tempoEstimado: Math.round(min + rng() * (max - min)),
          publico: item.publico,
          niveis: item.niveis
        });
        numero += 1;
      }
    }
  }

  return perguntas;
}

export function gerarRespondentes(rng, total = 220) {
  const respondentes = [];

  for (let i = 0; i < total; i += 1) {
    const papel = PAPEIS[Math.floor(rng() * PAPEIS.length)];
    let nivel = NIVEIS[Math.floor(rng() * NIVEIS.length)];
    if (PAPEIS_LIDERANCA.includes(papel) && nivel === "junior") nivel = "pleno";

    const afinidade = {};
    for (const dimensao of DIMENSOES) afinidade[dimensao] = rng();

    const afinidadeFormato = {};
    for (const formato of FORMATOS) afinidadeFormato[formato] = rng();

    respondentes.push({
      id: `R${String(i + 1).padStart(3, "0")}`,
      papel,
      nivel,
      idade: 22 + Math.floor(rng() * 37),
      baseResposta: 0.6 + rng() * 0.8,
      afinidade,
      afinidadeFormato
    });
  }

  return respondentes;
}

export function probabilidadesResposta(respondente, pergunta) {
  const compativel = contextoCompativel(respondente, pergunta);

  let score = -2.6 + respondente.baseResposta;
  score += (respondente.afinidade[pergunta.dimensao] - 0.5) * 1.4;
  score += (respondente.afinidadeFormato[pergunta.formato] - 0.5) * 1.0;
  score -= (pergunta.tempoEstimado - 30) / 120;
  score += compativel ? 2.6 : -2.0;

  const pValida = sigmoid(score);
  const pInvalida = compativel ? 0.04 : 0.34;

  return { pValida, pInvalida };
}

export function gerarHistorico(respondentes, perguntas, rng) {
  return respondentes.map((respondente) => {
    const respostas1 = [];
    const respostas2 = [];
    const invalidas1 = [];
    const invalidas2 = [];

    for (const pergunta of perguntas) {
      for (const [chave, invalida] of [["1", invalidas1], ["2", invalidas2]]) {
        const { pValida, pInvalida } = probabilidadesResposta(respondente, pergunta);
        const ajuste = chave === "2" ? 0.85 + rng() * 0.3 : 1;
        const r = rng();

        if (r < pValida * ajuste) {
          if (chave === "1") respostas1.push(pergunta.id);
          else respostas2.push(pergunta.id);
        } else if (r < pValida * ajuste + pInvalida) {
          invalida.push(pergunta.id);
        }
      }
    }

    return { ...respondente, respostas1, respostas2, invalidas1, invalidas2 };
  });
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isMain) {
  const rng = rngFactory(42);
  const perguntas = gerarPerguntas(rng);
  const respondentes = gerarHistorico(gerarRespondentes(rng, 500), perguntas, rng);

  mkdirSync("data", { recursive: true });
  writeFileSync("data/perguntas.json", JSON.stringify(perguntas, null, 2));

  const limpos = respondentes.map(
    ({ afinidade, afinidadeFormato, baseResposta, ...resto }) => resto
  );
  writeFileSync("data/respondentes.json", JSON.stringify(limpos, null, 2));

  const totalPerguntas = perguntas.length;
  const validas = respondentes.reduce((t, r) => t + r.respostas1.length, 0) / respondentes.length;
  const invalidas =
    respondentes.reduce((t, r) => t + r.invalidas1.length, 0) / respondentes.length;

  console.log(`perguntas: ${totalPerguntas}`);
  console.log(`respondentes: ${respondentes.length}`);
  console.log(
    `rodada 1 - respostas validas: ${validas.toFixed(1)} de ${totalPerguntas} [${((validas / totalPerguntas) * 100).toFixed(1)}%]`
  );
  console.log(
    `rodada 1 - respostas "qualquer coisa": ${invalidas.toFixed(1)} [${((invalidas / totalPerguntas) * 100).toFixed(1)}%]`
  );
}