// Nearest hospitals to a point (the crash location), from OpenStreetMap via the Overpass API.
// No API key is needed. The dashboard server needs internet access. Nothing is invented: if the lookup fails,
// the caller gets an error and shows "could not load", never a made-up list.
import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { getUserBySession } from "../auth/_db";
import { readSessionToken } from "../auth/_cookie";
import { overpassQuery, nearestFromOverpass } from "./_nearest";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
const NO_STORE = { "Cache-Control": "no-store" };

// Public Overpass instances (see the OpenStreetMap wiki "Overpass API"); tried in order if one is busy or unreachable.
const ENDPOINTS = process.env.OVERPASS_URLS
  ? process.env.OVERPASS_URLS.split(",").map((u) => u.trim()).filter(Boolean) // optional override (also used for testing)
  : [
      "https://overpass-api.de/api/interpreter",
      "https://overpass.private.coffee/api/interpreter",
      "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ];
const RADII_M = [5000, 15000, 40000]; // widen the search until a few hospitals are found
const WANT = 3;
const TTL_MS = 24 * 3600 * 1000;
const cache = new Map(); // "lat,lon" (3 decimals, about 100 m) -> { t, data }

// Saved copy on disk: a lookup that worked once stays available when the public Overpass servers are busy or
// there is no internet (e.g. at the demo). Fresh for 7 days; kept as a last resort for 60 days.
const CACHE_FILE = path.join(process.cwd(), "data", "hospitals_cache.json");
const DISK_FRESH_MS = 7 * 24 * 3600 * 1000, DISK_KEEP_MS = 60 * 24 * 3600 * 1000;
function readDisk() { try { return JSON.parse(fs.readFileSync(CACHE_FILE, "utf8")); } catch { return {}; } }
function writeDisk(key, data) {
  try {
    const all = readDisk();
    all[key] = { t: Date.now(), data };
    fs.mkdirSync(path.dirname(CACHE_FILE), { recursive: true });
    fs.writeFileSync(CACHE_FILE, JSON.stringify(all));
  } catch (e) { console.error("[hospitals] could not save cache:", e.message); }
}
const RETRY_STATUS = new Set([429, 502, 503, 504]); // "busy" answers from the public servers: wait and retry
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Short, human-readable reason for a failed request (shown in the dashboard and in the server terminal).
function why(e) {
  const code = e?.cause?.code || e?.code;
  if (e?.name === "AbortError") return "timed out";
  if (code === "ENOTFOUND" || code === "EAI_AGAIN") return "no DNS / no internet";
  if (code === "ECONNREFUSED" || code === "ENETUNREACH" || code === "EHOSTUNREACH") return "network unreachable";
  if (code === "ETIMEDOUT" || code === "UND_ERR_CONNECT_TIMEOUT") return "connection timed out";
  if (code === "CERT_HAS_EXPIRED" || code === "CERT_NOT_YET_VALID") return "certificate date invalid (check the laptop's date and time)";
  if (/^Overpass \d+/.test(e?.message || "")) return e.message.replace("Overpass", "server replied");
  return code || e?.message || "unknown error";
}

async function overpass(query) {
  let lastErr = null;
  for (let round = 0; round < 3; round++) {
    let busy = false;
    for (const url of ENDPOINTS) {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 12000);
      try {
        const r = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/x-www-form-urlencoded", "User-Agent": "IntelliCrash-dashboard/1.0" },
          body: "data=" + encodeURIComponent(query),
          signal: ctrl.signal,
          cache: "no-store",
        });
        if (!r.ok) {
          if (RETRY_STATUS.has(r.status)) busy = true;
          throw new Error(`Overpass ${r.status}`);
        }
        return await r.json();
      } catch (e) {
        lastErr = e;
        console.error(`[hospitals] ${new URL(url).host}: ${why(e)}`);
      } finally {
        clearTimeout(timer);
      }
    }
    if (!busy) break;               // real network problem: retrying will not help
    if (round < 2) await sleep(2500 * (round + 1)); // servers are busy: wait (2.5 s, then 5 s) and try the list again
  }
  throw lastErr || new Error("Overpass unreachable");
}

export async function GET(req) {
  const user = getUserBySession(await readSessionToken());
  if (!user) return NextResponse.json({ error: "Not signed in." }, { status: 401, headers: NO_STORE });

  const sp = new URL(req.url).searchParams;
  const lat = Number(sp.get("lat")), lon = Number(sp.get("lon"));
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) {
    return NextResponse.json({ error: "lat and lon are required." }, { status: 400, headers: NO_STORE });
  }

  const key = `${lat.toFixed(3)},${lon.toFixed(3)}`;
  const hit = cache.get(key);
  if (hit && Date.now() - hit.t < TTL_MS) return NextResponse.json(hit.data, { headers: NO_STORE });

  const disk = readDisk()[key];
  if (disk && Date.now() - disk.t < DISK_FRESH_MS) {
    cache.set(key, { t: Date.now(), data: disk.data });
    return NextResponse.json(disk.data, { headers: NO_STORE });
  }

  try {
    let hospitals = [], radius = 0;
    for (const r of RADII_M) {
      radius = r;
      hospitals = nearestFromOverpass(await overpass(overpassQuery(lat, lon, r)), lat, lon, 5);
      if (hospitals.length >= WANT) break;
    }
    const data = { origin: { lat, lon }, radius_km: radius / 1000, source: "OpenStreetMap (Overpass API)", hospitals };
    cache.set(key, { t: Date.now(), data });
    writeDisk(key, data);
    return NextResponse.json(data, { headers: NO_STORE });
  } catch (e) {
    console.error("[hospitals]", e);
    if (disk && Date.now() - disk.t < DISK_KEEP_MS) {   // live lookup failed: use the older saved copy
      return NextResponse.json({ ...disk.data, source: `${disk.data.source} · saved copy from ${new Date(disk.t).toLocaleDateString("en-GB")}` }, { headers: NO_STORE });
    }
    const busy = /^Overpass (429|502|503|504)/.test(e?.message || "");
    const error = busy
      ? `The public hospital server (OpenStreetMap Overpass) is busy right now (${why(e)}). Please try again in a minute.`
      : `Could not reach the hospital lookup service (${why(e)}). The PC running the dashboard needs internet access.`;
    return NextResponse.json({ error }, { status: 502, headers: NO_STORE });
  }
}
