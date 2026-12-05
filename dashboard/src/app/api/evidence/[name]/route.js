// Dashboard browser: stream a stored evidence clip (signed-in users only, supports Range for seeking).
import { NextResponse } from "next/server";
import fs from "node:fs";
import { getUserBySession, findEvidenceFile } from "../../auth/_db";
import { readSessionToken } from "../../auth/_cookie";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const TYPES = { ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".avi": "video/x-msvideo" };

export async function GET(req, { params }) {
  const user = getUserBySession(await readSessionToken());
  if (!user) return NextResponse.json({ error: "Not signed in." }, { status: 401 });
  const { name } = await params;
  const f = findEvidenceFile(decodeURIComponent(name));
  if (!f) return NextResponse.json({ error: "Clip not found." }, { status: 404 });

  const headers = { "Content-Type": TYPES[f.ext] || "application/octet-stream", "Accept-Ranges": "bytes", "Cache-Control": "private, max-age=60" };
  let start = 0, end = f.size - 1, status = 200;
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.get("range") || "");
  if (m && (m[1] || m[2])) {
    if (m[1] === "") { start = Math.max(0, f.size - Number(m[2])); }
    else { start = Number(m[1]); if (m[2]) end = Math.min(Number(m[2]), f.size - 1); }
    if (start > end || start >= f.size) {
      return new NextResponse(null, { status: 416, headers: { "Content-Range": `bytes */${f.size}` } });
    }
    status = 206;
    headers["Content-Range"] = `bytes ${start}-${end}/${f.size}`;
  }
  headers["Content-Length"] = String(end - start + 1);
  const nodeStream = fs.createReadStream(f.path, { start, end });
  return new NextResponse(nodeStream, { status, headers });
}
