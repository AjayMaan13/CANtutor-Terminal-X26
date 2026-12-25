// Upload the same few clips over and over and time each one until its transcript is ready.
// Run through bench/transcript_cache_load.py, which starts the backend with and without the cache.
import http from "k6/http";
import exec from "k6/execution";
import { check, fail, sleep } from "k6";
import { Trend } from "k6/metrics";

const base = __ENV.BASE;
const clips = [1, 2, 3].map((n) => open(`${__ENV.CLIPS}/clip${n}.mp4`, "b"));
const ready = new Trend("transcript_ready_ms", true);

export const options = {
  scenarios: { uploads: { executor: "shared-iterations", vus: 1, iterations: Number(__ENV.UPLOADS), maxDuration: "30m" } },
  summaryTrendStats: ["avg", "med", "p(95)", "max"],
};

export default function () {
  const n = exec.scenario.iterationInTest % clips.length;
  const started = Date.now();
  const res = http.post(`${base}/api/upload`, { file: http.file(clips[n], `clip${n + 1}.mp4`, "video/mp4") });
  if (!check(res, { uploaded: (r) => r.status === 200 })) fail(`upload: ${res.status} ${res.body}`);
  const id = res.json("id");
  for (;;) {
    const state = http.get(`${base}/api/state`).json();
    const status = state.project && state.project.id === id ? state.transcript.status : null;
    if (status === "done") break;
    if (status === "failed" || Date.now() - started > 300000) fail(`transcript: ${status}`);
    sleep(0.05);
  }
  ready.add(Date.now() - started);
}

export function handleSummary(data) {
  return { [__ENV.OUT]: JSON.stringify(data.metrics.transcript_ready_ms.values) };
}
