// Pi -> dashboard: upload one evidence clip.  POST /api/evidence?name=<file>.mp4
// Body = the raw video bytes. Protected by the same x-ingest-key header as /api/ingest.
import { NextResponse } from "next/server";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { EVIDENCE_DIR, evidenceStem } from "../auth/_db";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
const NO_STORE = { "Cache-Control": "no-store" };
const MAX_BYTES = 200 * 1024 * 1024;
const ALLOWED_EXT = new Set([".mp4", ".webm", ".mov", ".avi"]);

function keyOk(got) {
  const want = Buffer.from(process.env.INGEST_KEY || "intellicrash-demo-key");
  const have = Buffer.from(String(got || ""));
  return have.length === want.length && crypto.timingSafeEqual(have, want);
}

export async function POST(req) {
  if (!keyOk(req.headers.get("x-ingest-key"))) {
    return NextResponse.json({ error: "Bad ingest key." }, { status: 401, headers: NO_STORE });
  }
  const name = new URL(req.url).searchParams.get("name") || "";
  const ext = path.extname(name).toLowerCase();
  const stem = evidenceStem(name);
  if (!stem || !ALLOWED_EXT.has(ext)) {
    return NextResponse.json({ error: "Bad file name (use letters, digits, . _ - and .mp4/.webm/.mov/.avi)." }, { status: 400, headers: NO_STORE });
  }
  const declared = Number(req.headers.get("content-length") || 0);
  if (declared > MAX_BYTES) {
    return NextResponse.json({ error: "Clip too large." }, { status: 413, headers: NO_STORE });
  }
  try {
    const buf = Buffer.from(await req.arrayBuffer());
    if (!buf.length) return NextResponse.json({ error: "Empty body." }, { status: 400, headers: NO_STORE });
    if (buf.length > MAX_BYTES) return NextResponse.json({ error: "Clip too large." }, { status: 413, headers: NO_STORE });
    fs.mkdirSync(EVIDENCE_DIR, { recursive: true });
    const finalPath = path.join(EVIDENCE_DIR, stem + ext);
    const tmp = finalPath + ".part";
    fs.writeFileSync(tmp, buf);
    fs.renameSync(tmp, finalPath); // atomic: a half-written file is never served
    return NextResponse.json({ ok: true, name: stem + ext, bytes: buf.length }, { headers: NO_STORE });
  } catch (e) {
    console.error("[evidence]", e);
    return NextResponse.json({ error: "Could not store clip." }, { status: 500, headers: NO_STORE });
  }
}
