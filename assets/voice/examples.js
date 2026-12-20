// Illustrative dialogue, never used as a transcript of recorded footage.
window.voiceExamples = [
  {
    id: 'bottle', title: 'Drive to the bottle',
    command: 'Eve, go to the bottle.',
    reply: 'Going to the bottle.',
    note: 'Our parser matches “bottle” to a label from EVE’s camera. Once the position is stable, WALL-E plans a route to a point just short of the bottle.'
  },
  {
    id: 'scene', title: 'Describe the room',
    command: 'Eve, what do you see?',
    reply: 'I see two bottles and a chair.',
    note: 'A single frame can fool the detector. We look back over five seconds and keep labels that appear in at least half the detection runs. EVE groups matching objects and counts them aloud.'
  },
  {
    id: 'choose', title: 'Clarify which bottle',
    command: 'Eve, go to the bottle.',
    reply: 'I see two bottles. Which one, left or right?',
    follow: 'The left one.',
    answer: 'Going to the selected bottle.',
    note: 'EVE remembers which bottle was on her left when she asked. Even if the camera turns, she checks for the bottle at that same spot before sending WALL-E.'
  },
  {
    id: 'follow', title: 'Conversation memory',
    command: 'Eve, where’s the cup?',
    reply: 'The cup is on my left, 1.4 metres from the robot.',
    follow: 'Go to it.',
    answer: 'Going to the selected cup.',
    note: 'For 12 seconds, “it” can refer to the cup. EVE checks that exactly one cup is still within 15 cm of the remembered position. If she can’t identify it, she asks you to name it again.'
  },
  {
    id: 'chair', title: 'Announce the arrival',
    command: 'Eve, go to the chair.',
    reply: 'Going to the chair.',
    update: 'I’ve reached the chair.',
    note: 'We connected EVE’s replies to the navigation state. She can announce “Almost there!” in the last 30 cm of the drive and reports arrival when the dashboard confirms it.'
  },
  {
    id: 'detour', title: 'Explain a detour',
    command: 'Eve, go to the cup.',
    reply: 'Going to the cup.',
    update: 'There’s an obstacle in my way. Recalculating my route.',
    note: 'The planner handles obstacles just as it does for a dashboard command. We added a spoken update when the planner reports a new route, with a six-second pause between warnings.'
  },
  {
    id: 'cancel', title: 'Cancel mid-drive',
    command: 'Never mind.',
    reply: 'Stopping. I will not go to the chair.',
    note: 'While WALL-E is heading to the chair, “never mind” cancels the goal without a wake word. Speech recognition takes time and can miss a command. We keep the dashboard Stop button within reach.'
  },
  {
    id: 'home', title: 'Return to the start',
    command: 'Eve, come back.',
    reply: 'I’m heading back to the start.',
    update: 'I’m back at the start.',
    note: 'The map saves WALL-E’s first valid position after a reset. EVE can send WALL-E back to that point as long as the map also knows where the robot is now.'
  }
]
