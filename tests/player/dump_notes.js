// node tests/player/dump_notes.js <file.mid>
// Prints the player's reading of a MIDI file as JSON (exact doubles):
//   {duration, notes: [[startTick, endTick, start, end, pitch, vel, ch, soundEnd, hand]], pedals: [[tick, time, ch, value]]}
'use strict';
const fs = require('fs');
const path = require('path');
const S2S = require(path.join(__dirname, '..', '..', 'sheet2synth', 'web', 'player', 'player.js'));

const song = S2S.core.loadSong(fs.readFileSync(process.argv[2]));
process.stdout.write(JSON.stringify({
  duration: song.duration,
  ticksPerBeat: song.ticksPerBeat,
  notes: song.notes.map((n) => [n.startTick, n.endTick, n.start, n.end, n.pitch, n.vel, n.ch, n.soundEnd, n.hand]),
  pedals: song.pedals.map((p) => [p.tick, p.time, p.ch, p.value]),
  measures: song.measures.length,
}));
