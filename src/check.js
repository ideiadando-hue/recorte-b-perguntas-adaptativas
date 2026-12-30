import { readFileSync } from "node:fs";
import { makeContext } from "./context.js";
import { encodePergunta, encodeRespondente } from "./encode.js";

const perguntas = JSON.parse(readFileSync("data/perguntas.json", "utf8"));
const respondentes = JSON.parse(readFileSync("data/respondentes.json", "utf8"));
const context = makeContext(perguntas, respondentes);

console.log("perguntas:", perguntas.length);
console.log("respondentes:", respondentes.length);
console.log("dimPergunta:", context.dimPergunta);
console.log("dimPerfil:", context.dimPerfil);
console.log("dimRespondente:", context.dimRespondente);
console.log("entrada da rede:", context.dimRespondente + context.dimPergunta);
console.log("shape pergunta:", encodePergunta(perguntas[0], context).shape);
console.log("shape respondente:", encodeRespondente(respondentes[0], context).shape);

const frio = { id: "R000", papel: "desenvolvedor", nivel: "pleno", idade: 30, respostas1: [] };
console.log("shape sem historico:", encodeRespondente(frio, context).shape);