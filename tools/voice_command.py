"""Talk to Reachy: "Reachy, what do you see?", "Reachy, go to the bottle", "stop".

Runs on the laptop, outside ROS and Docker. It hears through Reachy's microphones and answers
through Reachy's speaker (bridge.py's audio port), and acts through the field map page, like
its search box and "Drive to it" button.

    pip install -r tools/reachy_voice/requirements.txt        # once, on the laptop
    python tools/voice_command.py --reachy-host reachy-mini   # bridge.py running on Reachy
    python tools/voice_command.py --text                      # type instead of talking

Needs: bridge.py on Reachy (it serves the audio on port 8107 unless --audio-port 0), and the
stack launched with field_map:=true field_map_drive:=true, the page published on this computer
(http://127.0.0.1:8770 by default; in Docker, publish the port as in docs/handoff.md).

Commands move the robot, so they need the wake word first ("Reachy, ..." or "Eve, ...");
--no-wake-word turns that off. "Stop" works without it, any time.

    what do you see / list the objects    -> "I see two cups, a bottle and a laptop."
    go to / drive to / find the <object>  -> drives there, and says when it has found and reached it
    where is the <object>                 -> how far it is from the robot
    status / are you there yet            -> what the goal driver is doing
    stop / cancel                         -> stops the robot
"""
import argparse
import os
import sys
import threading
import time

from reachy_voice import speech
from reachy_voice.assistant import Assistant
from reachy_voice.dashboard import Dashboard
from reachy_voice.listener import Segmenter

TICK = 0.5            # s between looks at the goal's progress


class Voice:
    """Says things through Reachy's speaker when connected, and always prints them."""

    def __init__(self, reachy=None):
        self.reachy = reachy
        self.lock = threading.Lock()

    def __call__(self, text):
        if not text:
            return
        print(f'Reachy: {text}', flush=True)
        with self.lock:
            if self.reachy is not None:
                sound = speech.synthesize(text)
                if sound is None:
                    print('  (no text-to-speech on this computer: printed only)', flush=True)
                else:
                    self.reachy.say(*sound)


def listen_loop(reachy, stt, bot, say, log=print):
    seg = Segmenter(rate=speech.protocol.AUDIO_RATE)
    next_tick = time.monotonic()
    log('Listening. Say: "Reachy, what do you see?" (Ctrl-C to quit)')
    while True:
        samples, speaking = reachy.read(timeout=0.1)
        if samples is None:
            log('Reachy closed the audio link.')
            return 1
        if speaking:
            seg.flush()                          # Reachy hearing itself
        else:
            for utterance in seg.feed(samples):
                text = stt(utterance)
                if not text:
                    continue
                log(f'heard: {text}')
                say(bot.handle(text))
        if time.monotonic() >= next_tick:
            next_tick = time.monotonic() + TICK
            say(bot.tick())


def text_loop(bot, say):
    stop = threading.Event()

    def ticker():
        while not stop.wait(TICK):
            say(bot.tick())

    threading.Thread(target=ticker, daemon=True).start()
    print('Type a command, e.g. "Reachy, what do you see?" (empty line or Ctrl-D to quit)')
    try:
        for line in sys.stdin:
            if not line.strip():
                break
            say(bot.handle(line))
    finally:
        stop.set()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reachy-host', default=os.environ.get('REACHY_HOST', 'reachy-mini'),
                        help='where bridge.py runs (default: $REACHY_HOST or reachy-mini)')
    parser.add_argument('--audio-port', type=int, default=speech.protocol.AUDIO_PORT)
    parser.add_argument('--dashboard', default='http://127.0.0.1:8770',
                        help='the field map page (default: http://127.0.0.1:8770)')
    parser.add_argument('--model', default='base.en',
                        help="Whisper model: tiny.en (fastest), base.en (default), small.en, or a folder")
    parser.add_argument('--no-wake-word', action='store_true',
                        help='act on every sentence, not only those starting with "Reachy"/"Eve"')
    parser.add_argument('--text', action='store_true',
                        help='type commands instead of speaking; replies still go to Reachy')
    parser.add_argument('--no-reachy', action='store_true',
                        help='with --text: do not connect to Reachy, print the replies only')
    args = parser.parse_args(argv)

    bot = Assistant(Dashboard(args.dashboard), require_wake=not args.no_wake_word)
    reachy = None
    if not args.no_reachy:
        try:
            reachy = speech.ReachyAudio(args.reachy_host, args.audio_port)
        except OSError as err:
            print(f'Cannot reach the audio link at {args.reachy_host}:{args.audio_port} ({err}). '
                  'Is bridge.py running on Reachy?', file=sys.stderr)
            if not args.text:
                return 1
    say = Voice(reachy)
    try:
        if args.text:
            return text_loop(bot, say)
        stt = speech.Transcriber(args.model)
        say('Hello. I am listening.')
        return listen_loop(reachy, stt, bot, say)
    except KeyboardInterrupt:
        return 0
    finally:
        if reachy is not None:
            reachy.close()


if __name__ == '__main__':
    sys.exit(main())
