// Forwards /api/v1/* to the LankaTax API from the server, so the browser never
// needs the API origin or CORS. When LANKATAX_PROXY_SECRET is set, it proves the
// request came through this app and names the browser's address, so the API
// can rate limit each visitor instead of this server.
import type { NextRequest } from "next/server";

// The ask endpoint times out after 90 s; leave room for the round trip.
export const maxDuration = 120;
const UPSTREAM_TIMEOUT_MS = 110_000;

const PROXY_SECRET_HEADER = "x-lankatax-proxy-secret";
const CLIENT_IP_HEADER = "x-lankatax-client-ip";

// Never forwarded upstream: hop-by-hop headers, values fetch sets itself, and
// our own proxy headers, which only this handler may set.
const DROP_REQUEST_HEADERS = new Set([
  "connection",
  "content-length",
  "host",
  "keep-alive",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  PROXY_SECRET_HEADER,
  CLIENT_IP_HEADER,
]);

// fetch has already decoded the body, so its framing headers no longer apply.
const DROP_RESPONSE_HEADERS = new Set([
  "connection",
  "content-encoding",
  "content-length",
  "keep-alive",
  "transfer-encoding",
]);

// On Vercel both headers carry the visitor's address and are set by the
// platform, so a browser cannot forge them.
function clientIp(request: NextRequest): string | null {
  const realIp = request.headers.get("x-real-ip")?.trim();
  if (realIp) return realIp;
  const forwarded = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  return forwarded || null;
}

function errorResponse(status: number, code: string, detail: string): Response {
  return Response.json({ code, detail }, { status });
}

async function forward(request: NextRequest): Promise<Response> {
  const apiUrl = (process.env.LANKATAX_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
  const secret = process.env.LANKATAX_PROXY_SECRET;
  const target = `${apiUrl}${request.nextUrl.pathname}${request.nextUrl.search}`;

  const headers = new Headers();
  request.headers.forEach((value, name) => {
    if (!DROP_REQUEST_HEADERS.has(name)) headers.set(name, value);
  });
  if (secret) {
    headers.set(PROXY_SECRET_HEADER, secret);
    const ip = clientIp(request);
    if (ip) headers.set(CLIENT_IP_HEADER, ip);
  }

  const hasBody = request.method !== "GET" && request.method !== "HEAD";
  let upstream: Response;
  try {
    upstream = await fetch(target, {
      method: request.method,
      headers,
      body: hasBody ? await request.arrayBuffer() : undefined,
      redirect: "manual",
      cache: "no-store",
      // Stop the upstream call when the browser goes away (e.g. mid-stream),
      // so the API cancels the answer run instead of finishing it for nobody.
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(UPSTREAM_TIMEOUT_MS)]),
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "TimeoutError") {
      return errorResponse(504, "gateway_timeout", "The API took too long to respond");
    }
    return errorResponse(502, "upstream_unreachable", "The API is unreachable");
  }

  const responseHeaders = new Headers();
  upstream.headers.forEach((value, name) => {
    if (!DROP_RESPONSE_HEADERS.has(name)) responseHeaders.append(name, value);
  });
  return new Response(upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: responseHeaders,
  });
}

export const GET = forward;
export const POST = forward;
export const PUT = forward;
export const PATCH = forward;
export const DELETE = forward;
