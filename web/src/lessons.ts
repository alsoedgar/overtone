import { clipDrag, notes, recognition, tour, training, trainingGuess } from './lessonScenes';
import { frequencies, peakDrag, separation } from './lessonSignals';
import type { Scene } from './lessonMotion';

type Chapter = [name: string, firstCaption: string, secondCaption: string];

export interface Lesson {
  id: 'tour' | 'frequencies' | 'stems' | 'notes' | 'training' | 'recognition';
  name: string;
  title: string;
  purpose: string;
  examples: [string, number][];
  draw: Scene;
  steps: [Chapter, Chapter, Chapter, Chapter];
  // Override the default still, 0.4 chapters into each half-chapter caption.
  stills?: Partial<Record<number, number>>;
  control: string;
  unit: string;
  min: number;
  max: number;
  initial: number;
  // Fixed scene for the free-play diagram, in chapters.
  previewTime: number;
  drag?: { pixelsPerUnit: number };
  hint: (value: number) => string;
  question: string;
  choices: [string, string];
  answer: 0 | 1;
  why: string;
  build: string;
  strength: string;
  limit: string;
  tool: string;
  view: string;
}

export const lessons: Lesson[] = [
  {
    id: 'tour', name: 'Studio tour', title: 'Can you take the singer out?', draw: tour,
    purpose: 'Overtone can turn one recording into a backing track and a score you can follow.',
    examples: [['Full mix', 100], ['Half voice', 50], ['Drums only', 0]],
    steps: [
      ['Start with one song',
        'You want to sing with the band. All you have is one recording with the singer already in it.',
        'Overtone estimates separate tracks, called stems. Here the voice is blue and the drums are orange.'],
      ['Find the clues',
        'How can it tell them apart? The voice keeps vibrating between the sharp bursts below.',
        'Listen as the voice fades out. The short, sharp drum hits keep their shape.'],
      ['Trace the melody',
        'Now look at the voice on its own. Where the waves get closer together, the pitch rises.',
        'Overtone groups the vibrations into notes. The tune rises through C, E and G.'],
      ['Sing along',
        'Watch the blocks become notes on the five lines of a musical staff. Higher notes sit higher on the page.',
        'Each note lights up when you should sing it. That gives you a guide even with the singer muted.'],
    ],
    control: 'Vocal level', unit: '%', min: 0, max: 100, initial: 100,
    previewTime: .6,
    hint: v => v === 0 ? 'The drums are still there. Bring the voice back to see both parts.' :
      'Slide to zero. Which wave stays the same?',
    question: 'Why does the app have to estimate the voice?',
    choices: ['The mic recorded one mix', 'The mic recorded two files'], answer: 0,
    why: 'The mic captured the combined wave, so the app has to infer which sounds made it.',
    build: 'I built the audio engine in C++20 and the browser controls in TypeScript. A local server connects them. One playback clock keeps the wave, the notes and the score together.',
    strength: 'The built-in tools work offline on local files. Once Overtone has separated the parts, you can remix them without running the analysis again.',
    limit: 'A singer and a guitar can share a pitch. Turning down the voice may also take away some guitar. Larger models need extra downloads and memory.',
    tool: 'Open Karaoke', view: 'karaoke',
  },
  {
    id: 'frequencies', name: 'Frequencies', title: 'How do you find a hidden tone?', draw: frequencies,
    purpose: 'The Analyzer can spot two pitches even when your ear hears one blended sound.',
    examples: [['330 Hz', 330], ['440 Hz', 440], ['660 Hz', 660]],
    steps: [
      ['Count the turns',
        'Each moving dot draws a wave. The faster dot draws more waves in the same time and sounds higher.',
        'The orange wave repeats twice as fast. We count repeats per second in hertz (Hz).'],
      ['Blend the tones',
        'A microphone adds both waves together. Where one pushes up and the other pushes down, they partly cancel.',
        'Now all we see is one white line. Can we work backward and find the two tones that made it?'],
      ['Spin the mix',
        'Wrap the wave around a circle. At the wrong speed, the pushes point in different directions and cancel out.',
        'At 220 Hz the same tone pushes the same way each turn. Watch the gold pointer stretch out.'],
      ['Reveal the peaks',
        'Try many speeds and plot the strength of each match. A tall peak means a strong tone at that speed.',
        'Hear the higher tone rise? Its orange peak moves right. The blue peak stays at 220 Hz.'],
    ],
    previewTime: 3.88, drag: peakDrag,
    stills: { 6: .49, 7: .44 },
    control: 'Higher tone', unit: ' Hz', min: 330, max: 660, initial: 440,
    hint: v => v === 440 ? 'Listen to each tone, then both. Raise the orange tone to 660 Hz.' :
      'Orange repeats ' + Number((v / 220).toFixed(2)) + ' times per blue cycle. Listen for the change.',
    question: 'What happens when a tone goes from 220 to 440 Hz?',
    choices: ['It gets twice as loud', 'It repeats twice as fast'], answer: 1,
    why: 'Frequency controls pitch. The height of the wave affects how loud the tone sounds.',
    build: 'I implemented a fast Fourier transform (FFT) in C++. It measures frequencies in short slices of sound. Lining those slices up makes a picture of changing sound called a spectrogram.',
    strength: 'A frequency plot makes individual tones easier to see in a complicated wave. You can watch the Analyzer while your recording plays.',
    limit: 'A very short slice can blur nearby pitches together. Real notes also contain quieter tones that can look like separate notes.',
    tool: 'Open Analyzer', view: 'analysis',
  },
  {
    id: 'stems', name: 'Stems', title: 'Can you practice with the band?', draw: separation,
    purpose: 'Lower the recorded drums, keep the other instruments and play the missing part yourself.',
    examples: [['Full drums', 100], ['Half drums', 50], ['Mute drums', 0]],
    steps: [
      ['Turn sound into a map',
        'Picture a landscape made of sound. Each ridge shows where a sound is strong.',
        'Look down from above. Time runs to the right, and higher pitches sit nearer the top.'],
      ['Follow a held note',
        'Imagine holding down one piano key. Its pitch stays almost the same as the seconds pass.',
        'Follow the blue trail across the map. A long horizontal line is a clue to a ringing note.'],
      ['Catch the drum hits',
        'A drum hit is brief, but it spreads across many pitches. Look for tall orange stripes.',
        'At a crossing, a drum and a note share the same spot. Overtone estimates how much belongs to each.'],
      ['Make your backing track',
        'The two patterns become separate waves again. One rings smoothly. The other has short bursts.',
        'Listen as the drum hits fade away. The blue note keeps ringing. Now you can play the drums.'],
    ],
    previewTime: 2.82,
    control: 'Drum level', unit: '%', min: 0, max: 100, initial: 100,
    hint: v => v === 0 ? 'Only the held note remains in this example. Turn the hits back up to find the crossings.' :
      'Lower the drum level and follow the orange stripes. What stays behind?',
    question: 'Which shape suggests a long, steady note?',
    choices: ['A tall stripe', 'A horizontal trail'], answer: 1,
    why: 'A steady note stays at the same height while time moves to the right.',
    build: 'I compare each spot with the ones beside it and the ones above and below it. That separates ringing sounds from hits. In Studio, this method is called HPSS. Pitch and left-right balance help identify the parts.',
    strength: 'The built-in method runs without model files. An optional model called HTDemucs can also separate guitar and piano into their own tracks.',
    limit: 'A sharp guitar sound can look like a drum. The diagram uses clean shapes to explain the idea. Real recordings have many overlapping trails.',
    tool: 'Open Karaoke', view: 'karaoke',
  },
  {
    id: 'notes', name: 'Notes & tab', title: 'Where do I play that note?', draw: notes,
    purpose: 'Turn a phrase you like into a first draft of guitar tab, a map of which strings to play.',
    examples: [['As played', 0], ['Halfway', 50], ['On beat', 100]],
    steps: [
      ['Follow the pitch',
        'Imagine learning a guitar phrase by ear. Watch the blue trace climb and fall. Each letter names a note.',
        'Wiggling a string makes its pitch waver. Overtone keeps those small bends together as one note.'],
      ['Measure each note',
        'Group each stretch into a block. Its left edge tells you when to start playing.',
        'The width tells you how long to hold it. Notice how the E lasts longer than the C.'],
      ['Find the beat',
        'Tap your foot. The yellow lines mark beats. The gray marks show when the player actually played.',
        'The notes slide onto the beats. This makes the score easier to read, but it can change the feel.'],
      ['Play it on a guitar',
        'The six lines are strings. Watch the first 1 land on the B string. Press just behind the first metal fret.',
        'A 0 means play an open string. Follow the gold ring to see which string and fret come next.'],
    ],
    stills: { 6: .28 },
    control: 'Snap to beat', unit: '%', min: 0, max: 100, initial: 35,
    previewTime: 2.9,
    hint: v => v === 100 ? 'The blocks now start on the beats. The gray marks show how the player actually timed them.' :
      'Slide toward 100% to move each note closer to a foot tap.',
    question: 'Two blocks start together. Which note lasts longer?',
    choices: ['The wider block', 'The higher block'], answer: 0,
    why: 'Width shows time. Height tells you the pitch.',
    build: 'I used a pitch tracker called YIN for single melodies and a separate detector for chords. Overtone compares ways to play the whole phrase to avoid awkward jumps. VexFlow draws the score.',
    strength: 'You can fix a pitch, change the fret or adjust timing before exporting notes to another music app as MIDI or MusicXML.',
    limit: 'Snapping every note to a beat can erase the feel of a performance. Several strings can play the same pitch, so a suggested fingering may differ from the original.',
    tool: 'Open Score & tab', view: 'score',
  },
  {
    id: 'training', name: 'Training', title: 'How did I teach it to hear a voice?', draw: training,
    purpose: 'When two sounds overlap, a model can learn clues from examples where we know the separate parts.',
    examples: [['No change', 0], ['Slow', 15], ['Half the gap', 50]],
    steps: [
      ['Give it an example',
        'I mixed sounds and kept the original parts. That gives me an answer to check the model against.',
        'My U-Net checks the gold square and the sounds around it. It guesses 20% voice. The answer is 80%.'],
      ['Measure the mistake',
        'The orange ball is the guess. A bigger mistake puts it higher up the curve. The lowest point is the answer.',
        'Close part of the gap and the ball rolls downhill. A halfway step takes the guess from 20% to 50%.'],
      ['Learn in small steps',
        'Each dot marks another attempt. Smaller steps need more attempts to get close to the target.',
        'After six tries, the guess is close to 80%. But has the model learned anything beyond this example?'],
      ['Test a new voice',
        'Try a new singer. The answer changes to 35%. How far off is the old guess now?',
        'I check the model on recordings it has never trained on. That tells me how well it handles new sounds.'],
    ],
    control: 'Gap closed per update', unit: '%', min: 0, max: 90, initial: 50,
    previewTime: 2.89,
    hint: v => v === 0 ? 'The guess stays at 20%. Try a small step to get it moving.' :
      'Six updates bring the guess to ' + trainingGuess(v, 6).toFixed(1) + '%. The target is 80%.',
    question: 'Which test shows whether the model can handle a new singer?',
    choices: ['Repeat a training clip', 'Try an unseen recording'], answer: 1,
    why: 'A new recording tests whether the learned patterns work beyond the original examples.',
    build: 'I built a neural network in C++ called a U-Net. It shrinks the sound map twice to see wider patterns, then brings back fine detail. Training adjusts 7,220 numbers inside the network to reduce mistakes.',
    strength: 'The trained model fits in about 29 KB. It estimates voice, bass, drums and everything else on your computer, even offline.',
    limit: 'This animation uses one adjustable rule. Real training changes thousands of numbers and can get worse before it improves. Synthetic voices miss details of real singers.',
    tool: 'Open Pipeline', view: 'pipeline',
  },
  {
    id: 'recognition', name: 'Recognition', title: 'Which recording is this?', draw: recognition,
    purpose: 'With Overtone’s command-line tools, you can identify a noisy clip from your own collection.',
    examples: [['No shift', 0], ['+3 seconds', 3], ['+6 seconds', 6]],
    steps: [
      ['Pick out landmarks',
        'Imagine a song playing in a busy café. Which details could you still recognize through the chatter?',
        'Keep the strongest tones. Each dot marks a pitch and a moment in time. The faint dots are background sounds.'],
      ['Connect the dots',
        'Instead of relying on a single tone, remember two pitches and the time between them.',
        'Start recording late and the gap stays the same. A collection of these pairs is an audio fingerprint.'],
      ['Line up the clip',
        'Compare the orange clip with a blue recording in your library. The same shape appears a little later.',
        'Watch the orange clip slide to the right. When the lines stand straight up, the two patterns match.'],
      ['Count the votes',
        'Each matching pair votes for a time shift. Watch where the votes collect.',
        'All four pairs agree. The clip starts three seconds into the recording. One pair alone could be a fluke.'],
    ],
    drag: clipDrag,
    stills: { 7: .47 },
    control: 'Clip offset', unit: ' s', min: 0, max: 6, initial: 0,
    previewTime: 2.78,
    hint: v => v === 3 ? 'All five peaks line up at +3 seconds. The background dots still disagree.' :
      'Slide the clip until all five bright dots line up with the recording below.',
    question: 'If the clip starts late, what stays the same?',
    choices: ['The gap between two tones', 'The time on the clock'], answer: 0,
    why: 'The tones move together in time. Their spacing survives the shift.',
    build: 'I built a local lookup table for the command-line recognition tools. It maps pairs of peaks to recordings and times. A pair shared by many songs gets less weight.',
    strength: 'A short clip can match even with background noise. The app only needs to search compact clues from the recordings you added to the index.',
    limit: 'The recording must already be in the local index. A cover or a big change in speed or tuning may change the pattern enough to prevent a match.',
    tool: 'Explore the Analyzer', view: 'analysis',
  },
];
