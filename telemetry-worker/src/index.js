import { DASHBOARD_HTML } from "./dashboard.js";

const UUID_V4_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const VERSION_RE = /^\d+\.\d+\.\d+(?:[.-][0-9A-Za-z]+)*$/;
const SHELL_VER_RE = /^[0-9A-Za-z._-]{0,32}$/;

const VALID_EVENTS = new Set(["install", "upgrade", "active"]);
const VALID_UPGRADE_VIA = new Set([
  "none",
  "new_install",
  "legacy_migration",
  "hot_update",
  "installer_upgrade",
  "rollback",
]);
const VALID_CHANNELS = new Set(["china", "global", "unknown"]);
const VALID_OS = new Set(["win10", "win11", "win", "unknown"]);

const MAX_BODY_BYTES = 2048;
const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REQUESTS = 20;
const RATE_BUCKET_CLEANUP_THRESHOLD = 5000;
const BEIJING_UTC_OFFSET_MINUTES = 8 * 60;
const MINUTES_PER_DAY = 1440;
const MAX_VERSION_LENGTH = 32;
const DEFAULT_STATS_DAYS = 30;
const MAX_STATS_DAYS = 365;
const VERSIONS_QUERY_LIMIT = 100;
const MATRIX_QUERY_LIMIT = 50;

const SQL_UPSERT_USER = `INSERT INTO users (
       cid, first_seen_date, last_seen_date, current_ver, channel, first_via, os, shell_ver, updated_at
     ) VALUES (?1, ?2, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
     ON CONFLICT(cid) DO UPDATE SET
       last_seen_date = CASE WHEN excluded.last_seen_date > users.last_seen_date THEN excluded.last_seen_date ELSE users.last_seen_date END,
       current_ver = excluded.current_ver,
       channel = CASE WHEN excluded.channel != 'unknown' THEN excluded.channel ELSE users.channel END,
       os = CASE WHEN excluded.os != 'unknown' THEN excluded.os ELSE users.os END,
       shell_ver = CASE WHEN excluded.shell_ver != '' THEN excluded.shell_ver ELSE users.shell_ver END,
       updated_at = excluded.updated_at`;

const SQL_INSERT_EVENT = `INSERT OR IGNORE INTO daily_events (
       day, cid, event, ver, prev_ver, upgrade_via, channel, shell_ver, os, created_at
     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)`;

const SQL_STATS_OVERVIEW = `SELECT
         (SELECT COUNT(*) FROM users) AS total_users,
         (SELECT COUNT(DISTINCT cid) FROM daily_events WHERE day = ?1) AS dau,
         (SELECT COUNT(DISTINCT cid) FROM daily_events WHERE day >= ?2) AS wau,
         (SELECT COUNT(DISTINCT cid) FROM daily_events WHERE day >= ?3) AS mau,
         (SELECT COUNT(DISTINCT cid) FROM daily_events WHERE day = ?1 AND event = 'install' AND upgrade_via = 'new_install') AS today_new_installs,
         (SELECT COUNT(DISTINCT cid) FROM daily_events WHERE day = ?1 AND event = 'upgrade' AND upgrade_via = 'hot_update') AS today_hot_updates,
         (SELECT COUNT(DISTINCT cid) FROM daily_events WHERE day = ?1 AND event = 'upgrade' AND upgrade_via = 'rollback') AS today_rollbacks`;

const SQL_STATS_VERSIONS = `SELECT
         e.ver AS ver,
         COUNT(DISTINCT e.cid) AS total_users_reached,
         COUNT(DISTINCT CASE WHEN e.day >= ?1 THEN e.cid END) AS active_users_in_window,
         (SELECT COUNT(*) FROM users u WHERE u.current_ver = e.ver) AS current_users,
         COUNT(DISTINCT CASE WHEN e.event = 'upgrade' AND e.upgrade_via = 'hot_update' THEN e.cid END) AS hot_updates_to_ver,
         COUNT(DISTINCT CASE WHEN e.event = 'upgrade' AND e.upgrade_via = 'installer_upgrade' THEN e.cid END) AS installer_upgrades_to_ver,
         COUNT(DISTINCT CASE WHEN e.event = 'install' AND e.upgrade_via = 'new_install' THEN e.cid END) AS new_installs_on_ver,
         COUNT(DISTINCT CASE WHEN e.event = 'install' AND e.upgrade_via = 'legacy_migration' THEN e.cid END) AS legacy_migrations_to_ver,
         COUNT(DISTINCT CASE WHEN e.event = 'upgrade' AND e.upgrade_via = 'rollback' THEN e.cid END) AS rollbacks_to_ver
       FROM daily_events e
       GROUP BY e.ver
       ORDER BY MAX(e.day) DESC, total_users_reached DESC
       LIMIT ${VERSIONS_QUERY_LIMIT}`;

const SQL_STATS_MATRIX = `SELECT
         prev_ver,
         ver,
         upgrade_via,
         COUNT(DISTINCT cid) AS users
       FROM daily_events
       WHERE day >= ?1 AND event = 'upgrade'
       GROUP BY prev_ver, ver, upgrade_via
       ORDER BY users DESC
       LIMIT ${MATRIX_QUERY_LIMIT}`;

const SQL_STATS_CHANNELS = `SELECT channel, COUNT(*) AS users
       FROM users
       GROUP BY channel
       ORDER BY users DESC`;

const SQL_STATS_TREND = `SELECT
         day,
         COUNT(DISTINCT cid) AS dau,
         COUNT(DISTINCT CASE WHEN event = 'install' AND upgrade_via = 'new_install' THEN cid END) AS new_installs,
         COUNT(DISTINCT CASE WHEN event = 'install' AND upgrade_via = 'legacy_migration' THEN cid END) AS legacy_migrations,
         COUNT(DISTINCT CASE WHEN event = 'upgrade' AND upgrade_via = 'hot_update' THEN cid END) AS hot_updates,
         COUNT(DISTINCT CASE WHEN event = 'upgrade' AND upgrade_via = 'installer_upgrade' THEN cid END) AS installer_upgrades,
         COUNT(DISTINCT CASE WHEN event = 'upgrade' AND upgrade_via = 'rollback' THEN cid END) AS rollbacks
       FROM daily_events
       WHERE day >= ?1
       GROUP BY day
       ORDER BY day ASC`;

// In-memory per-isolate rate limiter; client IPs are never written to D1.
const rateBuckets = new Map();

/**
 * Clear all in-memory per-isolate rate-limiter buckets (primarily for test isolation).
 */
export function resetRateLimiter() {
  rateBuckets.clear();
}

/**
 * Check and advance the fixed-window rate-limit counter for one caller key.
 *
 * @param {string} key Ephemeral client identifier (e.g. connecting IP; never persisted).
 * @param {number} [nowMs=Date.now()] Reference UNIX timestamp in milliseconds.
 * @returns {boolean} True when the request is permitted; false when rate-limited.
 */
export function checkRateLimit(key, nowMs = Date.now()) {
  if (!key) return true;
  const bucket = rateBuckets.get(key);
  if (!bucket || nowMs >= bucket.resetAt) {
    if (rateBuckets.size > RATE_BUCKET_CLEANUP_THRESHOLD) {
      for (const [bucketKey, entry] of rateBuckets) {
        if (nowMs >= entry.resetAt) rateBuckets.delete(bucketKey);
      }
    }
    rateBuckets.set(key, { count: 1, resetAt: nowMs + RATE_LIMIT_WINDOW_MS });
    return true;
  }
  if (bucket.count >= RATE_LIMIT_MAX_REQUESTS) {
    return false;
  }
  bucket.count += 1;
  return true;
}

/**
 * Format a Date into YYYY-MM-DD in Beijing time (UTC+8).
 *
 * @param {Date} [now=new Date()] Reference Date instance.
 * @param {number} [offsetDays=0] Whole-day offset relative to `now`.
 * @returns {string} ISO date string (YYYY-MM-DD) in UTC+8.
 */
export function beijingDate(now = new Date(), offsetDays = 0) {
  const shifted = new Date(
    now.getTime() + (BEIJING_UTC_OFFSET_MINUTES + offsetDays * MINUTES_PER_DAY) * 60_000
  );
  return shifted.toISOString().slice(0, 10);
}

/**
 * Validate and normalize an incoming anonymous telemetry ping JSON object.
 *
 * @param {unknown} raw Parsed JSON request body.
 * @returns {{ ok: true, data: object } | { ok: false, error: string }} Validation outcome.
 */
export function validatePayload(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ok: false, error: "Payload must be a JSON object." };
  }
  const cid = typeof raw.cid === "string" ? raw.cid.trim().toLowerCase() : "";
  if (!UUID_V4_RE.test(cid)) {
    return { ok: false, error: "Invalid cid (expected UUIDv4)." };
  }
  const event = typeof raw.event === "string" ? raw.event.trim() : "";
  if (!VALID_EVENTS.has(event)) {
    return { ok: false, error: "Invalid event." };
  }
  const ver = typeof raw.ver === "string" ? raw.ver.trim().replace(/^v/i, "") : "";
  if (!ver || ver.length > MAX_VERSION_LENGTH || !VERSION_RE.test(ver)) {
    return { ok: false, error: "Invalid ver." };
  }
  const prevVerRaw = typeof raw.prev_ver === "string" ? raw.prev_ver.trim().replace(/^v/i, "") : "";
  if (prevVerRaw && (prevVerRaw.length > MAX_VERSION_LENGTH || !VERSION_RE.test(prevVerRaw))) {
    return { ok: false, error: "Invalid prev_ver." };
  }
  const upgradeVia = typeof raw.upgrade_via === "string" ? raw.upgrade_via.trim() : "none";
  if (!VALID_UPGRADE_VIA.has(upgradeVia)) {
    return { ok: false, error: "Invalid upgrade_via." };
  }
  const channel = typeof raw.channel === "string" ? raw.channel.trim().toLowerCase() : "unknown";
  if (!VALID_CHANNELS.has(channel)) {
    return { ok: false, error: "Invalid channel." };
  }
  const os = typeof raw.os === "string" ? raw.os.trim().toLowerCase() : "unknown";
  if (!VALID_OS.has(os)) {
    return { ok: false, error: "Invalid os." };
  }
  const shellVer = typeof raw.shell_ver === "string" ? raw.shell_ver.trim() : "";
  if (!SHELL_VER_RE.test(shellVer)) {
    return { ok: false, error: "Invalid shell_ver." };
  }
  return {
    ok: true,
    data: {
      cid,
      event,
      ver,
      prev_ver: prevVerRaw,
      upgrade_via: upgradeVia,
      channel,
      os,
      shell_ver: shellVer,
    },
  };
}

function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const enc = new TextEncoder();
  const ba = enc.encode(a);
  const bb = enc.encode(b);
  if (ba.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ba.length; i += 1) {
    diff |= ba[i] ^ bb[i];
  }
  return diff === 0;
}

function jsonResponse(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      ...extraHeaders,
    },
  });
}

function isAuthorized(request, env) {
  const token = typeof env.ADMIN_TOKEN === "string" ? env.ADMIN_TOKEN.trim() : "";
  if (!token) return false;
  const header = request.headers.get("authorization") || "";
  const match = header.match(/^Bearer\s+(.+)$/i);
  if (!match) return false;
  return constantTimeEqual(match[1].trim(), token);
}

async function handlePing(request, env, now = new Date()) {
  const clientIp =
    request.headers.get("cf-connecting-ip") ||
    request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ||
    "";
  if (!checkRateLimit(clientIp, now.getTime())) {
    return jsonResponse({ error: "Rate limit exceeded." }, 429);
  }

  const contentLength = Number(request.headers.get("content-length") || "0");
  if (Number.isFinite(contentLength) && contentLength > MAX_BODY_BYTES) {
    return jsonResponse({ error: "Payload too large." }, 413);
  }

  const rawText = await request.text();
  if (rawText.length > MAX_BODY_BYTES) {
    return jsonResponse({ error: "Payload too large." }, 413);
  }

  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return jsonResponse({ error: "Invalid JSON." }, 400);
  }

  const checked = validatePayload(parsed);
  if (!checked.ok) {
    return jsonResponse({ error: checked.error }, 400);
  }

  const payload = checked.data;
  const day = beijingDate(now, 0);
  const isoNow = now.toISOString();
  const firstVia = payload.event === "install" ? payload.upgrade_via : "unknown";

  const upsertUser = env.DB.prepare(SQL_UPSERT_USER).bind(
    payload.cid,
    day,
    payload.ver,
    payload.channel,
    firstVia,
    payload.os,
    payload.shell_ver,
    isoNow
  );

  const insertEvent = env.DB.prepare(SQL_INSERT_EVENT).bind(
    day,
    payload.cid,
    payload.event,
    payload.ver,
    payload.prev_ver,
    payload.upgrade_via,
    payload.channel,
    payload.shell_ver,
    payload.os,
    isoNow
  );

  await env.DB.batch([upsertUser, insertEvent]);
  return new Response(null, { status: 204, headers: { "cache-control": "no-store" } });
}

async function handleStats(request, env, now = new Date()) {
  if (!isAuthorized(request, env)) {
    return jsonResponse({ error: "Unauthorized." }, 401);
  }

  const url = new URL(request.url);
  const rawDays = Number.parseInt(url.searchParams.get("days") || String(DEFAULT_STATS_DAYS), 10);
  const days = Number.isFinite(rawDays)
    ? Math.min(Math.max(rawDays, 1), MAX_STATS_DAYS)
    : DEFAULT_STATS_DAYS;

  const today = beijingDate(now, 0);
  const wauStart = beijingDate(now, -6);
  const mauStart = beijingDate(now, -29);
  const windowStart = beijingDate(now, -(days - 1));

  const [overviewRes, versionsRes, matrixRes, channelsRes, trendRes] = await env.DB.batch([
    env.DB.prepare(SQL_STATS_OVERVIEW).bind(today, wauStart, mauStart),
    env.DB.prepare(SQL_STATS_VERSIONS).bind(windowStart),
    env.DB.prepare(SQL_STATS_MATRIX).bind(windowStart),
    env.DB.prepare(SQL_STATS_CHANNELS),
    env.DB.prepare(SQL_STATS_TREND).bind(windowStart),
  ]);

  return jsonResponse({
    generated_at: now.toISOString(),
    today,
    days,
    overview: overviewRes.results?.[0] || {},
    versions: versionsRes.results || [],
    hot_update_matrix: matrixRes.results || [],
    channels: channelsRes.results || [],
    daily_trend: trendRes.results || [],
  });
}

/**
 * Route an incoming Cloudflare Worker HTTP request across health, ping, stats, and dashboard.
 *
 * @param {Request} request Incoming Fetch API Request.
 * @param {{ DB: object, ADMIN_TOKEN?: string }} env Cloudflare Worker bindings.
 * @param {Date} [now=new Date()] Injected reference clock for deterministic tests.
 * @returns {Promise<Response>} HTTP Response.
 */
export async function handleRequest(request, env, now = new Date()) {
  const url = new URL(request.url);
  if (request.method === "GET" && url.pathname === "/health") {
    return jsonResponse({ ok: true });
  }
  if (request.method === "POST" && url.pathname === "/v1/ping") {
    return handlePing(request, env, now);
  }
  if (request.method === "GET" && url.pathname === "/v1/stats") {
    return handleStats(request, env, now);
  }
  if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/dashboard")) {
    return new Response(DASHBOARD_HTML, {
      status: 200,
      headers: {
        "content-type": "text/html; charset=utf-8",
        "cache-control": "no-store",
      },
    });
  }
  return jsonResponse({ error: "Not found." }, 404);
}

export default {
  async fetch(request, env) {
    return handleRequest(request, env);
  },
};
