"""Live demo: stream a request word by word and show the agent's filters, its state and the commit.

    python demo.py "I want Strydo running shoes in white, size nine, sorry, I meant size ten"
    python demo.py --delay 0.35 "mujhe kaala Urbanyx jacket saadhe teen hazaar tak, M size chahiye"
    python demo.py --max-wasted 1 "I want black running shoes from Strydo size nine under 4000 please"
    python demo.py --audio sample.wav --delay 0.25    # voice demo (optional STT backend)

Uses the same Tools class as evaluate.py, so every search is counted; the product title shown at
the end is the one the agent's own (counted) search returned.
"""
import argparse
import sys
import time

from agent import Agent
from evaluate import Tools

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def transcribe_audio(path=None, use_mic=False):
    """Optional speech-to-text bridge (faster-whisper, openai-whisper, or SpeechRecognition)."""
    if path:
        try:
            from faster_whisper import WhisperModel
            model = WhisperModel("base", device="cpu", compute_type="int8")
            segs, _ = model.transcribe(path)
            return " ".join(s.text.strip() for s in segs).strip()
        except ImportError:
            pass
        try:
            import whisper
            return whisper.load_model("base").transcribe(path)["text"].strip()
        except ImportError:
            pass
        try:
            import speech_recognition as sr
            rec = sr.Recognizer()
            with sr.AudioFile(path) as src:
                audio = rec.record(src)
            return rec.recognize_google(audio)
        except ImportError:
            raise SystemExit(
                "Voice demo requires an optional STT package: pip install faster-whisper "
                "(or openai-whisper, or SpeechRecognition)."
            )
    if use_mic:
        try:
            import speech_recognition as sr
        except ImportError:
            raise SystemExit("Mic mode requires: pip install SpeechRecognition pyaudio")
        rec = sr.Recognizer()
        with sr.Microphone() as src:
            print("Listening... speak your shopping request now.")
            audio = rec.listen(src, phrase_time_limit=12)
        return rec.recognize_google(audio)
    return ""


def state_label(st):
    if st["pending"]:
        return "· waiting (phrase not finished)"
    if st["unresolved"]:
        return "· twist pending (waiting for the new value)"
    if st["twist"]:
        return "· twist read"
    if st["closer"]:
        return "· closing phrase"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds between words")
    ap.add_argument("--max-wasted", type=int, default=0,
                    help="tunable cap on wasted searches per request (>=1 enables early prefetch)")
    ap.add_argument("--audio", help="path to a WAV/MP3 audio file to transcribe and stream")
    ap.add_argument("--mic", action="store_true", help="capture live microphone audio via STT")
    args = ap.parse_args()
    if args.audio or args.mic:
        transcript = transcribe_audio(path=args.audio, use_mic=args.mic)
        print(f"transcript: {transcript}\n")
        words = transcript.split()
    else:
        if not args.text:
            ap.error("provide request text, --audio FILE, or --mic")
        words = " ".join(args.text).split()

    tools = Tools()
    agent = Agent(tools, max_wasted_searches=args.max_wasted)
    agent.start("demo")
    print(f"slot reader: {'on (onnxruntime)' if agent.model else 'off (rules only)'}  "
          f"| wasted-search cap: {agent.max_wasted_searches}\n")
    print(f"{'#':>2}  {'word':14} {'category':13} {'colour':7} {'size':4} {'brand':10} {'max ₹':6}  event")
    committed_at = None
    prev_searches = 0
    for t, w in enumerate(words, 1):
        out = agent.observe(w) or {}
        f = out.get("filters", {})
        if out.get("commit"):
            committed_at = t
            event = f"COMMIT {out['commit']}"
        elif tools.searches > prev_searches:
            event = f"· early prefetch search (#{tools.searches})"
        else:
            event = state_label(agent.state)
        prev_searches = tools.searches
        cells = [str(f.get(k) or "-") for k in ("category", "colour", "size", "brand", "max_price")]
        print(f"{t:>2}  {w[:14]:14} {cells[0]:13} {cells[1]:7} {cells[2]:4} {cells[3]:10} "
              f"{cells[4]:6}  {event}")
        if args.delay:
            time.sleep(args.delay)
    final = agent.finish()
    title = agent.last_hit["title"] if agent.last_hit else ""
    print(f"\nfinal answer: {final}  {title}")
    if committed_at:
        print(f"committed after word {committed_at} of {len(words)} "
              f"(earliness {(len(words) - committed_at) / len(words):.0%})")
    print(f"searches used: {tools.searches} (wasted {max(0, tools.searches - 1)})")


if __name__ == "__main__":
    main()
