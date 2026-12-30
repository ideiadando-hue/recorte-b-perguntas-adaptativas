import pg from "pg";

const { Client } = pg;

const URL_PADRAO = "postgres://postgres:postgres@localhost:5432/postgres";

export async function conectar(url = process.env.DATABASE_URL ?? URL_PADRAO) {
  const client = new Client({ connectionString: url });
  await client.connect();
  return client;
}

export async function fechar(client) {
  await client.end();
}

export function paraVetor(lista) {
  return `[${lista.map((n) => Number(n).toFixed(6)).join(",")}]`;
}

export async function prepararBanco(client, { dimensaoPergunta, dimensaoRespondente }) {
  await client.query("CREATE EXTENSION IF NOT EXISTS vector");

  await client.query("DROP TABLE IF EXISTS pergunta_vectors");
  await client.query("DROP TABLE IF EXISTS respondente_vectors");

  await client.query(`
    CREATE TABLE pergunta_vectors (
      id text PRIMARY KEY,
      meta jsonb NOT NULL,
      vector vector(${dimensaoPergunta}) NOT NULL
    )
  `);

  await client.query(`
    CREATE TABLE respondente_vectors (
      id text PRIMARY KEY,
      meta jsonb NOT NULL,
      vector vector(${dimensaoRespondente}) NOT NULL
    )
  `);

  await client.query(
    "CREATE INDEX pergunta_vectors_cos ON pergunta_vectors USING hnsw (vector vector_cosine_ops)"
  );
  await client.query(
    "CREATE INDEX respondente_vectors_cos ON respondente_vectors USING hnsw (vector vector_cosine_ops)"
  );
}

export async function gravarPerguntas(client, registros) {
  for (const registro of registros) {
    await client.query(
      `INSERT INTO pergunta_vectors (id, meta, vector)
       VALUES ($1, $2::jsonb, $3::vector)
       ON CONFLICT (id) DO UPDATE SET meta = EXCLUDED.meta, vector = EXCLUDED.vector`,
      [registro.id, JSON.stringify(registro.meta), paraVetor(registro.vetor)]
    );
  }
}

export async function gravarRespondentes(client, registros) {
  for (const registro of registros) {
    await client.query(
      `INSERT INTO respondente_vectors (id, meta, vector)
       VALUES ($1, $2::jsonb, $3::vector)
       ON CONFLICT (id) DO UPDATE SET meta = EXCLUDED.meta, vector = EXCLUDED.vector`,
      [registro.id, JSON.stringify(registro.meta), paraVetor(registro.vetor)]
    );
  }
}

export async function perguntasProximas(client, vetor, { limite = 20, papel, nivel } = {}) {
  const condicoes = [];
  const parametros = [paraVetor(vetor)];

  if (papel) {
    parametros.push(papel);
    condicoes.push(`meta->'publico' ? $${parametros.length}`);
  }

  if (nivel) {
    parametros.push(nivel);
    condicoes.push(`meta->'niveis' ? $${parametros.length}`);
  }

  parametros.push(limite);

  const where = condicoes.length ? `WHERE ${condicoes.join(" AND ")}` : "";

  const { rows } = await client.query(
    `SELECT id, meta, 1 - (vector <=> $1::vector) AS similaridade
     FROM pergunta_vectors
     ${where}
     ORDER BY vector <=> $1::vector
     LIMIT $${parametros.length}`,
    parametros
  );

  return rows;
}