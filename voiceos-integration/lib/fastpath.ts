/**
 * The "right here" fast path. The VoiceOS `transcript` hook sees the final
 * Agent Mode transcript before the agent runs; short directing commands are
 * recognised here and sent straight to the backend so the agent never runs,
 * which removes the routing latency that would make every cut land late.
 */

export interface FastCommand {
  tool: string;
  args: Record<string, unknown>;
}

const WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const spokenNumber = (s: string) => (WORDS.includes(s) ? WORDS.indexOf(s) + 1 : Number(s));

// ------------------------------------------------------------------ exact times ("cut at 22 seconds")
const UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
  "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

/** "twenty two seconds" → "22 seconds", "a minute fifteen" → "1 minute 15", 0–99 only. */
export function digitsFromWords(text: string): string {
  return text
    .replace(/\ban? (minute|second)\b/g, "1 $1")
    .replace(new RegExp(`\\b(${TENS.filter(Boolean).join("|")})(?:[ -](${UNITS.slice(1, 10).join("|")}))?\\b`, "g"),
      (_, tens: string, unit?: string) => String(TENS.indexOf(tens) * 10 + (unit ? UNITS.indexOf(unit) : 0)))
    .replace(new RegExp(`\\b(${UNITS.join("|")})\\b`, "g"), (w: string) => String(UNITS.indexOf(w)));
}

// 22 · 22.5 · 22 seconds · 1:15 · 1 minute 15 · 1 minute and 15 seconds · the 30 second mark
const TIME = String.raw`(?:the )?(\d+:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)? ?(?:minutes?|mins?)(?: (?:and )?\d+(?:\.\d+)?(?: ?(?:seconds?|secs?))?)?|\d+(?:\.\d+)?(?: ?(?:seconds?|secs?|s))?)(?: (?:second )?mark)?`;
const ORIGINAL = String.raw`(?: (?:in|of) the (?:original|raw)(?: video| clip| take)?)?`;
const timeline = (m: RegExpMatchArray) => (/(original|raw)/.test(m[0]) ? { timeline: "original" } : {});
// verbs are literals from this file, never user input.
// nosemgrep: javascript.lang.security.audit.detect-non-literal-regexp.detect-non-literal-regexp
const at = (verbs: string) => new RegExp(`^(?:${verbs}) at ${TIME}${ORIGINAL}$`);

type Rule = [RegExp, (m: RegExpMatchArray) => FastCommand];

/** Exact times: absolute, never "where it is now + N". Matched with spoken numbers turned into digits. */
const TIME_RULES: Rule[] = [
  [new RegExp(`^(?:go|jump|skip|seek|move|take me|scrub) (?:back )?to ${TIME}${ORIGINAL}$`), (m) => ({ tool: "seek", args: { time: m[1], ...timeline(m) } })],
  [/^(?:go|jump|skip) (?:back )?to the (?:start|beginning)$/, () => ({ tool: "seek", args: { time: "0" } })],
  [at("cut|cut it|split|split it|add a cut|put a cut|make a cut"), (m) => ({ tool: "cut_here", args: { at: m[1], ...timeline(m) } })],
  [at("zoom|zoom in|punch in|add a zoom"), (m) => ({ tool: "zoom_here", args: { at: m[1], ...timeline(m) } })],
  [at("slow ?mo|slow motion|slow it down"), (m) => ({ tool: "slowmo_here", args: { at: m[1], ...timeline(m) } })],
  [at("mark|add a marker|drop a marker|put a marker"), (m) => ({ tool: "mark_here", args: { at: m[1], ...timeline(m) } })],
  [at("delete the sentence|delete"), (m) => ({ tool: "delete_here", args: { at: m[1], scope: "sentence", ...timeline(m) } })],
];

const RULES: Rule[] = [
  [/^(play|play it|roll it|action|resume)$/, () => ({ tool: "playback", args: { action: "play" } })],
  [/^(pause|stop|hold on|hold it)$/, () => ({ tool: "playback", args: { action: "pause" } })],
  [/^(from the top|restart|play from the (start|top|beginning))$/, () => ({ tool: "playback", args: { action: "restart" } })],
  [/^(cut|cut here|cut it|cut it here|cut there|split|split this|split here)$/, () => ({ tool: "cut_here", args: {} })],
  [/^(zoom|zoom here|zoom in|zoom in here|punch in|punch in here)$/, () => ({ tool: "zoom_here", args: {} })],
  [/^(slow ?mo|slow ?mo this|slow ?mo here|slow motion|slow motion here|slow this down|slow it down)$/,
    () => ({ tool: "slowmo_here", args: {} })],
  [/^(mark|mark this|mark here|mark it|bad take|keep that|keep this)$/, (m) => ({
    tool: "mark_here",
    args: { label: m[1] === "bad take" ? "bad take" : m[1].startsWith("keep") ? "keep" : "marker" },
  })],
  [/^(delete this|delete this part|delete that|cut this out|cut that out|remove this)$/,
    () => ({ tool: "delete_here", args: {} })],
  [/^(undo|undo that|go back)$/, () => ({ tool: "undo", args: {} })],
  [/^(redo|redo that|put it back)$/, () => ({ tool: "redo", args: {} })],
  [/^(earlier|a bit earlier|a little earlier|too late)$/, () => ({ tool: "nudge_last", args: { direction: "earlier" } })],
  [/^(later|a bit later|a little later|too early)$/, () => ({ tool: "nudge_last", args: { direction: "later" } })],
  [/^caption (.{1,80}?) (here|now)$/, (m) => ({ tool: "caption_here", args: { text: m[1] } })],
  // Pointing by voice.
  [/^(next sentence|focus the next one)$/, () => ({ tool: "focus", args: { target: "sentence", move: "next" } })],
  [/^(previous sentence|focus the one before)$/, () => ({ tool: "focus", args: { target: "sentence", move: "previous" } })],
  [/^(select this|focus here|focus on this|focus this)$/, () => ({ tool: "focus", args: { target: "sentence", move: "here" } })],
  [/^(clear focus|clear the focus|deselect|unfocus)$/, () => ({ tool: "focus", args: { move: "clear" } })],
  [/^(?:focus|select)(?: on)? sentence(?: number)? (\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)$/,
    (m) => ({ tool: "focus", args: { target: "sentence", number: spokenNumber(m[1]) } })],
];

export function normalize(transcript: string): string {
  return transcript
    .toLowerCase()
    .replace(/(\d):(\d)/g, "$1\u0001$2") // keep 1:15 and 22.5 intact
    .replace(/(\d)\.(\d)/g, "$1\u0002$2")
    .replace(/[“”"'.,!?;:]/g, "")
    .replace(/\u0001/g, ":")
    .replace(/\u0002/g, ".")
    .replace(/-/g, " ")
    .replace(/^(okay|ok|and|now|alright|right|please)\s+/, "")
    .replace(/\s+(please|now)$/, "")
    .replace(/\s+/g, " ")
    .trim();
}

const BROWSER = /chrome|chromium|safari|firefox|msedge|microsoft edge|edgemac|\bedge\b|brave|opera|vivaldi|browser|zen/;

/**
 * Is a web browser the frontmost app? The manifest can't say: its `apps` filter
 * takes macOS bundle ids, which never match on Windows (apps there are reported
 * as e.g. "brave" / "chrome.exe"). So the hook listens everywhere and decides
 * here. If VoiceOS doesn't say what's in front, let the command through; the
 * backend only acts when an editor tab is actually connected.
 */
export function isBrowserInFront(frontmostApp: unknown): boolean {
  if (!frontmostApp || typeof frontmostApp !== "object") return true;
  const text = Object.values(frontmostApp as Record<string, unknown>)
    .filter((v): v is string => typeof v === "string")
    .join(" ")
    .toLowerCase();
  return text.trim() === "" || BROWSER.test(text);
}

export function parseFastCommand(transcript: string): FastCommand | null {
  const text = normalize(transcript);
  if (!text || text.split(" ").length > 14) return null;
  const timed = digitsFromWords(text);
  for (const [re, build] of TIME_RULES) {
    const m = timed.match(re);
    if (m) return build(m);
  }
  for (const [re, build] of RULES) {
    const m = text.match(re);
    if (m) return build(m);
  }
  return null;
}

/**
 * A whole request in one sentence ("Open Cut, import my latest video from Downloads, remove pauses and
 * filler words, smooth the cuts and add yellow captions"). Worth handling from any app, but only when it
 * is clearly about a video: the backend's parser then decides exactly what it means, and nothing runs
 * unless it understood every part.
 */
const WHOLE_EDIT = new RegExp(
  [
    String.raw`\bclean (?:it |this |that )?up\b`,
    String.raw`\b(?:remove|cut out|get rid of|take out|trim|strip|delete|drop)\b[^,.;]*\b(?:pauses?|silences?|silent|dead air|gaps|fillers?|filler words|ums?|uhs?|hesitations?)\b`,
    String.raw`\bsmooth(?:en|er)? (?:out )?(?:the |all the |my )?(?:jump )?(?:cuts?|edits?|transitions?)\b`,
    String.raw`\b(?:captions?|subtitles?)\b`,
  ].join("|"),
  "i",
);
const ABOUT_VIDEO = /\b(recording|video|clip|footage|take|download|filler|captions?|subtitles?|pauses|silences|cuts|cut!?)\b/i;

export function isWholeEditRequest(transcript: string): boolean {
  return WHOLE_EDIT.test(transcript) && ABOUT_VIDEO.test(transcript);
}
