# Voice commands through Reachy's microphones and speaker

Say "Eve, what do you see?" and Reachy answers through its own speaker: "I see two cups, an
apple and a bottle." Say "Eve, go to the bottle" and the TurtleBot drives there, the same as
typing `bottle` on the field map and pressing **Drive to it**. Reachy says when it has found the
bottle and when the robot has arrived. "Stop" stops it, and so does pressing Enter in the voice
tool's window.

**Status (2026-12-15):** tested on a laptop with no robot. That covers the parser, the speech
detector, the audio link against a stand-in for the SDK, the field map client against a fake page,
and the whole chain from a synthesized voice through Whisper and the listening loop (7 of 7
sentences understood, about 0.7 s each on the Windows laptop's CPU). **Not tried on Reachy yet:**
its microphones, its speaker, and a real drive. Follow [the first run](#first-run-with-reachy) in
order.

## How it fits together

```
Reachy's mics -> bridge.py (audio_link.py) == TCP 8107 ==> tools/voice_command.py on the laptop
                                                              speech detector -> Whisper -> parser
Reachy's speaker <- bridge.py <== TCP 8107 == OS text-to-speech <- reply
                                                              |
                                field map page (HTTP 8770): /state.json, /drive
                                                              |
                          field_map_node -> /eye/goal_object -> object_goal_node -> /goal -> planner
```

- **On Reachy**, `bridge.py` serves the microphones and speaker on port 8107 beside the camera
  (8106), from the SDK session it already has. It does no speech recognition: Reachy's CPU is busy
  with the camera, and Whisper is several times faster on the laptop.
- **On the laptop**, `tools/voice_command.py` runs outside ROS and outside Docker. It hears through
  Eve, transcribes with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`base.en`,
  offline after the first download), and speaks with the computer's own voice (`say` on macOS,
  System.Speech on Windows, espeak-ng on Linux), sent to Reachy's speaker.
- **It acts through the field map page**, the same `/state.json` and `/drive` the page's own
  buttons use. So no new ROS topic, and the page shows what the voice asked for.

## Stopping the robot

The voice "stop" is the slowest stop. It takes about a second (the end of the word, then Whisper).
Reachy also ignores its mics while it talks, so a "stop" said over "On my way." is not heard.
Use these instead when it matters:

- **Enter** in the voice tool's window (or `s` and Enter) sends the stop at once and cuts Reachy off.
  `q` and Enter quits.
- The field map's **Stop** button.
- A person next to the robot, every time it drives.

## Run it

1. **Reachy:** copy the bridge over again (include `gestures.py` and `audio_link.py`). The first
   time, check the audio first (see [the first run](#first-run-with-reachy)). Then start the bridge as
   usual (see [reachy_bridge/README.md](../reachy_bridge/README.md)). It prints
   `audio: waiting for the voice client on port 8107`. `--audio-port 0` turns the audio off.
2. **The stack**, with the page and driving on:

   ```bash
   ros2 launch eye_bringup robot.launch.py ... field_map:=true field_map_drive:=true
   ```

   Outside Docker, leave `field_map_host` at its default `127.0.0.1`. The page has no password, and
   with driving on, anyone who can open it can drive the robot. Only inside Docker, add
   `field_map_host:=0.0.0.0` and publish the port to this computer only (`-p 127.0.0.1:8770:8770`), as
   in [handoff.md](handoff.md#field-map-a-live-page-of-what-the-robots-know).
3. **The laptop**, outside Docker, once:

   ```bash
   pip install -r tools/reachy_voice/requirements.txt
   ```

   then

   ```bash
   python tools/voice_command.py --reachy-host reachy-mini
   ```

   Reachy says "Hello. I am listening." What it hears and answers is printed too. Press Enter to
   stop the robot.

To try it without talking, `python tools/voice_command.py --text` reads typed sentences and still
answers through Reachy. With `--no-reachy` as well, it needs only the field map page.

## What it understands

Commands that move the robot need the wake word first, "Eve", so talk in the room
doesn't send it anywhere. "Stop" never needs it.

| Say | What happens |
|---|---|
| Eve, what do you see? / list the objects | "I see two cups, an apple and a bottle." (what is on the map now) |
| Eve, go to / drive to / find the bottle | Sends the goal: "Going to the bottle." Then Eve announces the sighting, approach and arrival |
| Eve, where is the cup? | "The cup is 1.2 metres from the robot." |
| Eve, status / are we there yet? | What `object_goal_node` is doing |
| Stop / cancel / halt | Stops the robot (sends an empty drive) |
| Eve, help | Lists these |
| Eve, introduce yourself | "Hi! I'm Eve, your robotic navigation assistant." |
| Eve, how many bottles do you see? | Counts recent detections of the requested class. |
| Eve, what's closest to you? | Gives the closest detected object to the TurtleBot and the distance. |
| Eve, go to the closest bottle | Chooses by distance even if another has higher confidence. |
| Eve, come back | Returns to the first valid robot position since map startup or reset. |
| Eve, what are you doing? | Reports the current search, pause, reroute or goal state. |
| Eve, thank you | "You're welcome!" |
| Never mind | Stops a search or drive, even after an offer of help. |

Saying only "Eve" and pausing is fine. Eve silently takes the next sentence, within 6 s,
without the wake word.

Names are matched to the 80 classes YOLO knows: "mug" means cup, "water bottle" bottle, "phone"
cell phone, plurals and small mishearings are fine. Something YOLO can't detect ("spaceship") is
refused instead of sent. Something it knows but doesn't see right now is sent, and Reachy says it
will keep looking; after 20 s it says it still can't see it.

## Gestures and selected destinations

Use the updated bridge, map and laptop code together. To enable physical gestures, start the
robot-side bridge with `python bridge.py --gestures` in its usual environment with space
around the head. Without this flag, voice requests cannot move the head. Eve nods, shakes
her head for unknown commands, glances up to 12 degrees toward a target with a fresh camera
pose, and bobs with an antenna wiggle on arrival. The tracker takes priority. Check tracking
with the base stationary first. Use the audio port only on a trusted network.

Home and selected-object commands use `/navigate` with the page's driving switch on. The map
cancels the old search, waits for idle, and sends a normal planner goal. A selected object
must appear alone within 15 cm of its selected location for three stable detections. The
request expires after eight seconds if it cannot lock. Ordinary name searches can wait for
a missing object to appear. Use Stop to cancel them. Reset the map at the intended start.

## Following a drive

Start the updated stack and voice tool together. The live strip above the map shows the latest
addressed command, microphone levels, recognition activity and drive progress. The teal ring
follows the locked target even if someone searches for another object. Distance is measured
along the plan to the stopping point. A missing, partial or stale route has no estimate.

For voice goals Eve announces a stable sighting, obstacle replans, loss of an accepted camera
fix while following a path, the last 30 cm, and arrival. A routine plan update is silent.
The planner and controller emit event markers on the existing ROS log stream. Keep ROS logging
at INFO or more verbose for these two warnings. Speech is informational. The controller enforces
its own stops, independently of the audio connection. Enter and the map's Stop button still work
while Eve is talking.

## Options

| Option | Default | What it does |
|---|---|---|
| `--reachy-host` | `$REACHY_HOST` or `reachy-mini` | where `bridge.py` runs |
| `--dashboard` | `http://127.0.0.1:8770` | the field map page |
| `--model` | `base.en` | `tiny.en` is faster, `small.en` hears better, or a local model folder |
| `--no-wake-word` | off | act on every sentence |
| `--text`, `--no-reachy` | off | type instead of talk; without Reachy at all |

On the bridge, `--speaking-tail` (default 0.4 s) is how long after playback the mics still count as
hearing the speaker.

## First run with Reachy

Do these in order, and don't move on until each step works. Steps 1 to 4 never drive the robot.

1. **The laptop's voice.** Run `python tools/voice_command.py --text --no-reachy` and type
   "Eve, what do you see?". The reply should be printed and no "text-to-speech failed" line
   should appear. On a Mac this is the first test of `say`.
2. **Reachy's mics and speaker.** On Eve, with the bridge stopped, run
   `python audio_check.py` and talk while it records. It should print `microphones OK`, and you
   should hear the beep. Run it again with `bridge.py` running. If it fails only then, the camera
   session is holding the audio device. Try `python audio_check.py --media-backend gstreamer_no_video`
   beside the bridge. If that works, the audio has to move into its own process (not done yet).
   `audio_check.wav` holds what it recorded; copy it to the laptop and listen to it.
3. **Voice without driving.** Start the stack with `autonomy:=false` (and the page), the bridge,
   and `python tools/voice_command.py`. Try "what do you see", "where is the ...", "status" and
   "stop". Also check:
   - every sentence prints a `heard: ...` line. If nothing is heard, the thresholds are `floor`
     and `ratio` in `tools/reachy_voice/listener.py`.
   - no `heard:` line ever shows Reachy's own words. If one does, restart the bridge with a longer
     `--speaking-tail` (try 0.8).
   - the camera rate stays the same with the voice tool connected. Compare the bridge's stats line
     and `reachy_bridge_node`'s frame rate with and without it. If it drops by more than 10 %, set
     `AUDIO_CHUNK` to 0.2 s in `protocol.py`, or the audio has to move into its own process.
4. **Keyboard stop.** Press Enter: the page should show the goal cleared.
5. **A real drive**, only now, with a person next to the robot: "Eve, go to the bottle". Stop
   it once with Enter and once with the page's **Stop** button.

## Files

| File | What it is |
|---|---|
| `reachy_bridge/audio_link.py` | Robot side: mics to 16 kHz mono 16-bit chunks, say messages to the speaker |
| `reachy_bridge/audio_check.py` | On Reachy: records a few seconds, reports the level, plays a beep |
| `reachy_bridge/reachy_bridge/protocol.py` | Adds `AUDIO_PORT` and the audio, say, played and hush messages |
| `tools/voice_command.py` | The program you run |
| `tools/reachy_voice/listener.py` | Cuts the mic stream into sentences by loudness |
| `tools/reachy_voice/commands.py` | Sentence to command, spoken name to YOLO label, replies |
| `tools/reachy_voice/assistant.py` | What to do and say for each command, and the updates while driving |
| `tools/reachy_voice/speech.py` | Whisper, the OS voice, and the laptop end of the audio link |
| `tools/reachy_voice/dashboard.py` | The field map page as an API |

## Short follow-ups on the conversational memory branch

After a recognized command, ask another question within 12 seconds without saying Eve again.
A new named drive or a return home still needs the wake word. After "Eve, where's the bottle?"
say "Go to it" to drive to that same bottle. Eve checks for a single matching object still
within 15 cm of its previous location, then the map checks for stable detections again.

When more than one object matches, Eve asks for a choice. "Left" and "right" use the camera's
view at question time, or the field map when the camera pose is unavailable. "Closest" uses
the TurtleBot's position. An answer to a location question gives a distance only. An answer
to a drive request can move the robot. Stop or "never mind" clears the choice and cancels the
drive. The reference is temporary and is never read back from the transcript.
