"""Talk to Eve: "Eve, what do you see?", "Eve, go to the bottle", "stop".

Runs on the laptop, outside ROS and Docker. It hears through Eve's microphones and answers
through Eve's speaker (bridge.py's audio port), and acts through the field map page, like
its search box and "Drive to it" button.

    pip install -r tools/reachy_voice/requirements.txt        # once, on the laptop
    python tools/voice_command.py --reachy-host reachy-mini   # bridge.py running on Eve
    python tools/voice_command.py --text                      # type instead of talking

Needs: bridge.py on Eve (it serves the audio on port 8107 unless --audio-port 0), and the
stack launched with field_map:=true field_map_drive:=true, the page published on this computer
(http://127.0.0.1:8770 by default; in Docker, publish the port as in docs/handoff.md).

Commands move the robot, so they need the wake word first ("Eve, ...");
--no-wake-word turns that off. "Stop" works without it, any time.

    what do you see / list the objects    -> "I see two cups, a bottle and a laptop."
    go to / drive to / find the <object>  -> drives there, and says when it has found and reached it
    where is the <object>                 -> how far it is from the robot
    status / are you there yet            -> what the goal driver is doing
    stop / cancel                         -> stops the robot

Press Enter (or type s and Enter) in this window to stop the robot at once, without speech.
That, and the field map's Stop button, are the reliable stops: a spoken "stop" takes about a
second to recognise, and is not heard while Eve itself is talking. Keep a person by the robot.
"""
import _thread
import argparse
import os
import sys
import threading
import time

import numpy as np

from reachy_voice import commands, speech
from reachy_voice.assistant import Assistant
from reachy_voice.dashboard import Dashboard
from reachy_voice.listener import Segmenter
from reachy_voice.transcript import Transcript, serve
from reachy_voice.volume import ReachyVolume, VolumeError

TICK = 0.5            # s between looks at the goal's progress
STALL = 5.0           # s with no audio from Eve that counts as a dropped link
RETRY = 3.0           # s between tries to reconnect
BARGE_EVERY = 0.8     # s of Eve talking between looks for a spoken "stop"
BARGE_WINDOW = 1.6    # s of the latest microphone audio each look listens to


class Voice:
    """Says things through Eve's speaker when connected, and always prints them.

    Speaking runs on its own thread, so the microphones keep being read meanwhile. A reply
    (interrupt=True) cuts off whatever is still being said; an update waits its turn.
    """

    def __init__(self, reachy=None, log=print, transcript=None):
        self.reachy = reachy
        self.log = log
        self.transcript = transcript
        self.cond = threading.Condition()
        self.queue = []
        self.generation = 0             # bumped by every interrupt; older sentences are dropped
        self.busy = False
        self.closed = False
        self.warned = False
        self.current = ''               # the sentence being said now, so a stop in it isn't heard
        if reachy is not None:
            threading.Thread(target=self._run, daemon=True, name='voice').start()

    def __call__(self, text, interrupt=False):
        if not text:
            return
        self.log(f'EVE: {text}')
        if self.transcript is not None:
            self.transcript.add('reachy', text)
        if self.reachy is None:
            return
        with self.cond:
            if interrupt:
                self.generation += 1
                self.queue.clear()
                busy = self.busy
            else:
                busy = False
            self.queue.append((self.generation, text))
            self.cond.notify_all()
        if busy:
            self.hush()

    def hush(self):
        """Stop what Eve is saying now."""
        if self.reachy is None:
            return
        try:
            self.reachy.hush()
        except OSError:
            pass

    def idle(self):
        with self.cond:
            return not self.queue and not self.busy

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def _run(self):
        while True:
            with self.cond:
                while not self.queue and not self.closed:
                    self.cond.wait()
                if self.closed:
                    return
                generation, text = self.queue.pop(0)
                self.busy = True
            try:
                try:
                    sound = speech.synthesize(text)
                except speech.SpeechError as err:
                    sound = None
                    self.log(f'  (text-to-speech failed: {err}. Printed only.)')
                if sound is None:
                    if not self.warned:
                        self.warned = True
                        self.log('  (no text-to-speech on this computer: printed only)')
                    continue
                with self.cond:
                    stale = generation != self.generation
                reachy = self.reachy
                if not stale and reachy is not None:
                    self.current = text
                    try:
                        reachy.say(*sound)
                    finally:
                        self.current = ''
            except OSError:
                pass                            # the link dropped: main() reconnects; drop this one
            finally:
                with self.cond:
                    self.busy = False


def barge_stop(heard, saying):
    """Is `heard` (what the mics picked up while Eve talked) a person saying stop, and not Eve
    hearing herself? A stop word that is in the sentence she's saying now doesn't count."""
    if not heard or commands.parse(heard, require_wake=False).kind != 'stop':
        return False
    heard, saying = commands.normalise(heard), commands.normalise(saying or '')
    words = [m.group(0) for m in commands.STOP.finditer(heard)] or [heard]
    return any(word not in saying for word in words)


def keyboard_stop(bot, say, lines=None, log=print):
    """Enter (or s) on its own line stops the robot at once. q quits. Runs until stdin closes."""
    lines = sys.stdin if lines is None else lines
    for line in lines:
        key = line.strip().lower()
        if key in ('', 's', 'stop'):
            say.hush()
            log('(keyboard stop)')
            say(bot.stop(), interrupt=True)
        elif key in ('q', 'quit'):
            _thread.interrupt_main()
            return


def respond(bot, say, text, transcript, lock=None):
    """Handle one sentence (heard or typed) and say the reply. One at a time, under `lock`."""
    reply = None
    try:
        if transcript is not None:
            transcript.thinking(True)
        if lock is None:
            reply = bot.handle(text)
        else:
            with lock:
                reply = bot.handle(text)
        say(reply, interrupt=True)
    finally:
        if transcript is not None:
            transcript.thinking(False, text if reply else None)
    return reply


def listen_loop(reachy, stt, bot, say, log=print, clock=time.monotonic, transcript=None, lock=None,
                barge=True, stall=STALL, back=None):
    """Listen until the link closes (returns 1) or no audio comes for `stall` s (returns 2).
    back() is called once, when the first audio arrives (after a reconnect: it really works)."""
    lock = lock or threading.Lock()
    rate = speech.protocol.AUDIO_RATE
    talk, talk_len, since_look = [], 0, 0       # mic audio while Eve talks, for a spoken stop
    last_audio = clock()
    def heard(text):
        log(f'heard: {text}')
        if transcript is not None:
            transcript.add('you', text)

    seg = Segmenter(rate=speech.protocol.AUDIO_RATE)
    muted = False
    stopped_early = False      # an early clip was a stop: its sentence is already handled
    next_tick = clock()
    log('Listening. Say: "Eve, what do you see?"  Enter = stop the robot, q = quit.')
    while True:
        samples, speaking = reachy.read(timeout=0.1)
        if samples is None:
            log('Eve closed the audio link.')
            return 1
        if len(samples):
            last_audio = clock()
            if back is not None:
                back()
                back = None
        elif stall is not None and clock() - last_audio > stall:
            log(f'No audio from Eve for {stall:.0f} s: the link has stalled.')
            return 2
        if transcript is not None:
            transcript.microphone(samples, speaking)
        if transcript is not None and not transcript.mic_on:
            if not muted:
                log('(microphones off from the field map)')
            muted = True
            seg.flush()                          # muted from the page: ignore what is heard
            stopped_early = False
        elif speaking:
            seg.flush()                          # Eve hearing itself
            stopped_early = False
            if barge and len(samples):
                # Keep listening for "stop" over her own voice, so a long reply can't hide it.
                talk.append(samples)
                talk_len += len(samples)
                since_look += len(samples)
                while talk_len - len(talk[0]) >= BARGE_WINDOW * rate:
                    talk_len -= len(talk.pop(0))
                if since_look >= BARGE_EVERY * rate:
                    since_look = 0
                    text = stt(np.concatenate(talk))
                    if barge_stop(text, getattr(say, 'current', '')):
                        log('(heard a stop while talking)')
                        heard(text)
                        say.hush()
                        respond(bot, say, text, transcript, lock)
                        talk, talk_len = [], 0
        else:
            talk, talk_len, since_look = [], 0, 0
            if muted:
                log('(microphones on again)')
                muted = False
            for u in seg.events(samples):
                if u.early:
                    # A short start of a sentence: act on it only if it is already a stop.
                    text = stt(u.audio)
                    if text and commands.parse(text, require_wake=False).kind == 'stop':
                        heard(text)
                        respond(bot, say, text, transcript, lock)
                        stopped_early = True
                    continue
                if stopped_early and not u.extended:
                    stopped_early = False        # that "stop" was the whole sentence
                    continue
                stopped_early = False
                if transcript is not None:
                    transcript.thinking(True)
                text = stt(u.audio)
                if not text:
                    if transcript is not None:
                        transcript.thinking(False)
                    continue
                heard(text)
                respond(bot, say, text, transcript, lock)
        if clock() >= next_tick:
            next_tick = clock() + TICK
            with lock:
                update = bot.tick()
            say(update)


def text_loop(bot, say, transcript=None, lock=None):
    stop = threading.Event()
    lock = lock or threading.Lock()

    def ticker():
        while not stop.wait(TICK):
            with lock:
                update = bot.tick()
            say(update)

    threading.Thread(target=ticker, daemon=True).start()
    print('Type a command, e.g. "Eve, what do you see?" (empty line or Ctrl-D to quit)')
    try:
        for line in sys.stdin:
            if not line.strip():
                break
            if transcript is not None:
                transcript.add('you', line.strip())
            respond(bot, say, line.strip(), transcript, lock)
    finally:
        stop.set()
    deadline = time.monotonic() + 10.0          # let Eve finish the last reply
    while not say.idle() and time.monotonic() < deadline:
        time.sleep(0.05)
    return 0


def typed_command(bot, say, lock, log=print):
    """on_command for the transcript server: a command typed on the field map, as if heard.
    No wake word needed. Returns the reply, which is also spoken."""
    def run(text):
        log(f'typed: {text}', flush=True)
        transcript = getattr(say, 'transcript', None)
        if transcript is not None:
            transcript.add('you', text)
        words, woke = commands.strip_wake(commands.normalise(text))
        return respond(bot, say, text if woke else 'Eve, ' + text, transcript, lock)
    return run


def reconnect(connect, transcript=None, log=print, sleep=time.sleep, retry=RETRY):
    """Try connect() every `retry` s until it works, and return what it returned. The transcript
    says 'reconnecting' meanwhile (and until audio really arrives, see listen_loop's back);
    typed commands and the field map keep working."""
    if transcript is not None:
        transcript.reconnecting()
    tries = 0
    while True:
        try:
            link = connect()
            log('Connected to Eve again; waiting for her audio.', flush=True)
            return link                         # still 'reconnecting' until audio comes
        except OSError as err:
            if tries % 10 == 0:                 # every ~30 s, not every try
                log(f'Reconnecting to Eve ({err}); still trying every {retry:.0f} s. '
                    'Is the audio tunnel up and bridge.py running on Eve?', flush=True)
            tries += 1
            sleep(retry)


def countdown(seconds, transcript=None, sleep=time.sleep, log=print):
    """Warn before Eve first talks, here and on the field map, so a recording can start."""
    if transcript is not None:
        transcript.starting(seconds)
    left = int(round(seconds))
    if left > 0:
        log(f'Eve starts talking in {left} s. Start your recording now if you want one.', flush=True)
        for n in range(left, 0, -1):
            log(f'  {n}...', flush=True)
            sleep(1.0)
    if transcript is not None:
        transcript.listening()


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
                        help='act on every sentence, not only those starting with "Eve"')
    parser.add_argument('--text', action='store_true',
                        help='type commands instead of speaking; replies still go to Eve')
    parser.add_argument('--no-reachy', action='store_true',
                        help='with --text: do not connect to Eve, print the replies only')
    parser.add_argument('--no-reconnect', action='store_true',
                        help='quit when the audio link to Eve drops, instead of reconnecting')
    parser.add_argument('--no-barge-in', action='store_true',
                        help="don't listen for a spoken stop while Eve is talking")
    parser.add_argument('--gestures', action='store_true',
                        help="let Eve nod, shake her head, glance and wiggle her antennas as she "
                             'answers. Off by default: it moves her head, so only with no one near it')
    parser.add_argument('--reachy-api', default=None,
                        help="Eve's daemon, for her speaker volume (default: http://<reachy-host>:8000; "
                             'through an ssh tunnel, e.g. -L 8100:localhost:8000, give http://127.0.0.1:8100)')
    parser.add_argument('--transcript-port', type=int, default=8772,
                        help="serve what was heard and said for the field map's transcript strip, "
                             'on this computer only (default 8772; 0 = off)')
    parser.add_argument('--countdown', type=float, default=5.0,
                        help='seconds of warning before Eve first talks, e.g. to start a '
                             'recording (default 5; 0 = none)')
    args = parser.parse_args(argv)

    transcript = Transcript() if args.transcript_port else None
    volume = ReachyVolume(args.reachy_api or f'http://{args.reachy_host}:8000')
    try:
        level = volume.get()
        print(f'Reachy volume: {level}', flush=True)
        if transcript is not None:
            transcript.volume = level
    except VolumeError as err:
        print(f'No volume control: {err}', flush=True)
        volume = None

    def volume_changed(level):
        if transcript is not None:
            transcript.volume = level
    bot = Assistant(Dashboard(args.dashboard), require_wake=not args.no_wake_word,
                    volume=volume, on_volume=volume_changed,
                    log=lambda line: print(f'  ({line})', flush=True))
    reachy = None
    if not args.no_reachy:
        try:
            reachy = speech.ReachyAudio(args.reachy_host, args.audio_port)
        except OSError as err:
            print(f'Cannot reach the audio link at {args.reachy_host}:{args.audio_port} ({err}). '
                  'Is bridge.py running on Eve?', file=sys.stderr)
            if not args.text:
                return 1
    if reachy is not None and args.gestures:
        bot.gesture = reachy.gesture            # nods and head shakes: they move Eve's head
    say = Voice(reachy, log=lambda line: print(line, flush=True), transcript=transcript)
    lock = threading.Lock()             # typed commands from the page and heard ones, one at a time
    if transcript is not None:
        try:
            serve(transcript, args.transcript_port, on_command=typed_command(bot, say, lock),
                  on_volume=volume.set if volume is not None else None)
            print(f'Transcript and typed commands for the field map: '
                  f'http://127.0.0.1:{args.transcript_port}/transcript.json', flush=True)
        except OSError as err:
            print(f'No transcript: port {args.transcript_port} is busy ({err}).', file=sys.stderr)
            transcript = None
            say.transcript = None
    try:
        if args.text:
            if transcript is not None:
                transcript.listening()
            return text_loop(bot, say, transcript, lock)
        stt = speech.Transcriber(args.model)    # slow to load: count down after it
        countdown(args.countdown, transcript)
        threading.Thread(target=keyboard_stop, args=(bot, say), daemon=True,
                         name='keyboard-stop').start()
        say('Hello. I am listening.')
        back = None
        while True:
            code = listen_loop(reachy, stt, bot, say, transcript=transcript, lock=lock,
                               barge=not args.no_barge_in, back=back)
            if args.no_reconnect:
                return code
            # The link dropped or stalled: keep running and get it back.
            say.reachy = None                   # replies are printed and shown meanwhile
            bot.gesture = None
            reachy.close()
            reachy = reconnect(lambda: speech.ReachyAudio(args.reachy_host, args.audio_port),
                               transcript, log=print)

            def back(link=reachy):
                print('Audio from Eve again.', flush=True)
                if transcript is not None:
                    transcript.listening()
                say.reachy = link
                if args.gestures:
                    bot.gesture = link.gesture
                say("I'm back.")
    except KeyboardInterrupt:
        return 0
    finally:
        say.close()
        if reachy is not None:
            reachy.close()


if __name__ == '__main__':
    sys.exit(main())
