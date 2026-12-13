// Registry of machines lending memory to an ayni group (ADR-006, private section).
//
//   GET    /api/pool?pool=<pool_id>                         -> { nodes: [...] } fresh in the last 90 s
//   POST   /api/pool   { pool, write_key, node: {...} }     -> announce / refresh this node
//   DELETE /api/pool   { pool, write_key, node_id }         -> leave
//
// pool_id = sha256("ayni/pool/v1:" + group key)[:32] and write_key = sha256("ayni/write/v1:" + group key):
// the group key itself never reaches this server. The first write to a pool pins sha256(write_key);
// later writes must present the same write_key. The registry only says where machines are: every
// published address still requires the group key for anything (/agent/info, /lease/*, /step).
import { createHash, timingSafeEqual } from "node:crypto";
import { neon } from "@neondatabase/serverless";

const FRESH_S = 90;
const MAX_NODES = 64;
const HEX32 = /^[0-9a-f]{32}$/;
const HEX64 = /^[0-9a-f]{64}$/;
const NODE_ID = /^[0-9a-f]{16,32}$/;

const sha256 = (s) => createHash("sha256").update(s).digest("hex");

function bad(res, code, error) {
  res.status(code).json({ error });
}

function cleanNode(n) {
  if (!n || typeof n !== "object") throw new Error("node is required");
  const urls = Array.isArray(n.urls) ? n.urls : [];
  if (!urls.length || urls.length > 4) throw new Error("node.urls: 1 to 4 addresses");
  for (const u of urls) {
    if (typeof u !== "string" || u.length > 200 || !/^https?:\/\/[^\s/?#]+(:\d+)?\/?$/.test(u)) throw new Error(`bad url ${JSON.stringify(u)}`);
  }
  const num = (v, max) => {
    const x = Number(v);
    if (!Number.isFinite(x) || x < 0 || x > max) throw new Error("bad number");
    return x;
  };
  const str = (v, max) => {
    if (typeof v !== "string" || !v.length || v.length > max) throw new Error("bad string");
    return v;
  };
  if (!NODE_ID.test(n.id || "")) throw new Error("node.id: 16-32 hex chars");
  return {
    id: n.id,
    name: str(n.name, 64),
    urls,
    backend: str(n.backend, 16),
    max_mem_gb: num(n.max_mem_gb, 4096),
    hw_mem_gb: n.hw_mem_gb == null ? null : num(n.hw_mem_gb, 4096),
    state: str(n.state, 32),
    version: n.version == null ? null : str(String(n.version), 32),
  };
}

async function checkWrite(sql, pool, writeKey) {
  if (!HEX64.test(writeKey || "")) return "write_key: 64 hex chars";
  const h = sha256(writeKey);
  await sql`INSERT INTO pools (pool_id, write_hash) VALUES (${pool}, ${h}) ON CONFLICT (pool_id) DO NOTHING`;
  const [row] = await sql`SELECT write_hash FROM pools WHERE pool_id = ${pool}`;
  if (!row || !timingSafeEqual(Buffer.from(row.write_hash), Buffer.from(h))) return "wrong write_key for this pool";
  return null;
}

export default async function handler(req, res) {
  res.setHeader("Cache-Control", "no-store");
  if (!process.env.DATABASE_URL) return bad(res, 503, "registry not configured (DATABASE_URL)");
  const sql = neon(process.env.DATABASE_URL);
  try {
    if (req.method === "GET") {
      const pool = String(req.query.pool || "");
      if (!HEX32.test(pool)) return bad(res, 400, "pool: 32 hex chars");
      const rows = await sql`
        SELECT node_id AS id, name, urls, backend, max_mem_gb, hw_mem_gb, state, version,
               extract(epoch FROM now() - updated_at)::float AS age_s
        FROM nodes WHERE pool_id = ${pool} AND updated_at > now() - make_interval(secs => ${FRESH_S})
        ORDER BY name`;
      return res.status(200).json({ nodes: rows, fresh_s: FRESH_S });
    }
    const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
    const pool = String(body.pool || "");
    if (!HEX32.test(pool)) return bad(res, 400, "pool: 32 hex chars");
    if (req.method === "POST") {
      let node;
      try {
        node = cleanNode(body.node);
      } catch (e) {
        return bad(res, 400, e.message);
      }
      const err = await checkWrite(sql, pool, body.write_key);
      if (err) return bad(res, 403, err);
      const [{ n }] = await sql`SELECT count(*)::int AS n FROM nodes WHERE pool_id = ${pool} AND node_id <> ${node.id}
                                AND updated_at > now() - make_interval(secs => ${FRESH_S})`;
      if (n >= MAX_NODES) return bad(res, 429, `pool is full (${MAX_NODES} nodes)`);
      await sql`
        INSERT INTO nodes (pool_id, node_id, name, urls, backend, max_mem_gb, hw_mem_gb, state, version, updated_at)
        VALUES (${pool}, ${node.id}, ${node.name}, ${JSON.stringify(node.urls)}::jsonb, ${node.backend}, ${node.max_mem_gb},
                ${node.hw_mem_gb}, ${node.state}, ${node.version}, now())
        ON CONFLICT (pool_id, node_id) DO UPDATE SET name = EXCLUDED.name, urls = EXCLUDED.urls, backend = EXCLUDED.backend,
          max_mem_gb = EXCLUDED.max_mem_gb, hw_mem_gb = EXCLUDED.hw_mem_gb, state = EXCLUDED.state,
          version = EXCLUDED.version, updated_at = now()`;
      await sql`DELETE FROM nodes WHERE updated_at < now() - interval '1 day'`;
      return res.status(200).json({ ok: true, fresh_s: FRESH_S });
    }
    if (req.method === "DELETE") {
      const err = await checkWrite(sql, pool, body.write_key);
      if (err) return bad(res, 403, err);
      if (!NODE_ID.test(body.node_id || "")) return bad(res, 400, "node_id: 16-32 hex chars");
      await sql`DELETE FROM nodes WHERE pool_id = ${pool} AND node_id = ${body.node_id}`;
      return res.status(200).json({ ok: true });
    }
    res.setHeader("Allow", "GET, POST, DELETE");
    return bad(res, 405, "method not allowed");
  } catch (e) {
    console.error(e);
    return bad(res, 500, "registry error");
  }
}
