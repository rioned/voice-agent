/**
 * Drives the real page in Chromium, with a fake microphone, through a real
 * LiveKit conversation with Umvikana.
 *
 * Chromium replays var/browser-probe.wav as the microphone: silence while the
 * agent greets, then a Kinyarwanda question (tests/make_probe.py builds it).
 * This exercises what a person does: token -> LiveKit over the /lk proxy ->
 * Whisper -> gpt-6-luna -> Gemini TTS -> WebRTC playback, and the page around it.
 *
 *   .venv/bin/python tests/make_probe.py     # once
 *   node tests/browser_check.cjs             # against https://<LAN address>:8600
 *   UMVIKANA_URL=... CHROMIUM_PATH=... PLAYWRIGHT_PATH=... node tests/browser_check.cjs
 *   UMVIKANA_URL=https://umvikana.31-97-111-156.sslip.io UMVIKANA_KEY=<passcode> node tests/browser_check.cjs
 */
const { chromium } = require(process.env.PLAYWRIGHT_PATH || '/home/kali/.npm/_npx/9833c18b2d85bc59/node_modules/playwright-core');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

// Default: the LAN address, as another PC on the network would open it.
const lanAddress = Object.values(require('node:os').networkInterfaces()).flat()
  .find(i => i && i.family === 'IPv4' && !i.internal && !/^172\.1[78]\./.test(i.address))?.address || '127.0.0.1';
const URL = process.env.UMVIKANA_URL || `https://${lanAddress}:8600`;
const PROBE = path.resolve(__dirname, '../var/browser-probe.wav');
const OUT = path.resolve(__dirname, '../var/browser-check');

(async () => {
  assert.ok(fs.existsSync(PROBE), `missing fake-mic file: ${PROBE} (run tests/make_probe.py)`);
  fs.mkdirSync(OUT, { recursive: true });

  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_PATH || '/home/kali/.cache/ms-playwright/chromium-1237/chrome-linux64/chrome',
    args: [
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
      `--use-file-for-fake-audio-capture=${PROBE}%noloop`,
      '--autoplay-policy=no-user-gesture-required',
      '--enable-unsafe-swiftshader',      // headless has no GPU; software WebGL2
      '--use-angle=swiftshader',
    ],
  });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    permissions: ['microphone'],
    ignoreHTTPSErrors: true,             // over --lan, a CA this profile has not installed
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(`console: ${message.text()}`); });

  const report = { url: URL, steps: [] };
  const step = (name, detail = {}) => {
    report.steps.push({ name, ...detail });
    console.log(`  ok  ${name}`, Object.keys(detail).length ? JSON.stringify(detail) : '');
  };

  // A passcode-protected deployment: trade ?key= for the cookie, as a person does once.
  if (process.env.UMVIKANA_KEY) {
    await page.goto(`${URL}/?key=${encodeURIComponent(process.env.UMVIKANA_KEY)}`);
    assert.ok(!page.url().includes('key='), 'the passcode was left in the address bar');
  } else {
    await page.goto(URL);
  }
  assert.equal(await page.title(), 'Umvikana — umukozi uvuga Ikinyarwanda');
  assert.equal(await page.getAttribute('html', 'lang'), 'rw');
  step('page loads, in Kinyarwanda');

  await page.waitForFunction(
    () => ['ears', 'brain', 'voice'].every(n => document.querySelector(`#engine-${n}`).dataset.status === 'ready'),
    {}, { timeout: 60000 });
  await page.waitForSelector('#run:not([disabled])');
  step('ears, brain and voice ready');

  const drawn = await page.evaluate(async () => {
    const canvas = document.querySelector('#scene');
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    const copy = document.createElement('canvas');
    copy.width = canvas.width; copy.height = canvas.height;
    copy.getContext('2d').drawImage(canvas, 0, 0);
    const { data } = copy.getContext('2d').getImageData(0, 0, copy.width, copy.height);
    let lit = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i] > 8) lit++;
    return { litPixels: lit, fallbackHidden: document.querySelector('#scene-fallback').hidden };
  });
  assert.ok(drawn.fallbackHidden && drawn.litPixels > 500, `3D stage is not rendering: ${JSON.stringify(drawn)}`);
  step('3D stage is rendering', drawn);

  // Start: token, LiveKit through /lk, microphone published, agent dispatched.
  const clickedAt = Date.now();
  await page.click('#run');
  await page.waitForFunction(() => document.querySelector('#live-badge').textContent === 'KIRAKOMEJE', {}, { timeout: 30000 });
  step('conversation started');

  // Umvikana greets first, in Kinyarwanda, with an emotion.
  await page.waitForSelector('#turn-list .turn.agent .heard:not(:empty)', { timeout: 60000 });
  const greetingAfter = (Date.now() - clickedAt) / 1000;
  await page.waitForFunction(() => document.body.dataset.phase === 'speaking', {}, { timeout: 30000 });
  const seen = await page.evaluate(() => new Promise(resolve => {
    const result = { outputMeter: false, emotion: '' };
    const poll = setInterval(() => {
      if (parseFloat(document.querySelector('#level-out').style.width) > 0) result.outputMeter = true;
      const chip = document.querySelector('#emotion-chip').textContent;
      if (!chip.endsWith('—')) result.emotion = chip;
      if (result.outputMeter && result.emotion) { clearInterval(poll); resolve(result); }
    }, 100);
    setTimeout(() => { clearInterval(poll); resolve(result); }, 20000);
  }));
  const greeting = await page.$eval('#turn-list .turn.agent .heard', n => n.textContent.trim());
  assert.ok(seen.outputMeter, 'the agent was never heard: output meter stayed at zero');
  assert.ok(seen.emotion, 'no emotion was shown for the agent speech');
  step('agent greeted, audibly, with emotion', { greeting, afterSeconds: greetingAfter, ...seen });

  // The fake microphone asks its question; Whisper hears it; Umvikana answers.
  // Only the answers appear in Ikiganiro: the caller's transcribed words never do.
  await page.waitForFunction(() => document.querySelectorAll('#turn-list .turn.agent').length >= 2
      && document.querySelectorAll('#turn-list .turn.agent')[1].querySelector('.heard').textContent.trim().length > 3,
    {}, { timeout: 90000 });
  await page.waitForFunction(() => document.querySelector('#stat-latency-value').textContent !== '—', {}, { timeout: 30000 });
  const reply = await page.evaluate(() => ({
    text: document.querySelectorAll('#turn-list .turn.agent')[1].querySelector('.heard').textContent.trim(),
    mood: document.querySelectorAll('#turn-list .turn.agent')[1].querySelector('.turn-meta').textContent.trim(),
    latency: document.querySelector('#stat-latency-value').textContent,
  }));
  step('agent answered', reply);
  const shown = await page.evaluate(() => ({
    callerTurns: document.querySelectorAll('#turn-list .turn.user').length,
    text: document.querySelector('#turn-list').textContent,
  }));
  assert.equal(shown.callerTurns, 0, 'the caller\'s transcript is shown in Ikiganiro');
  assert.ok(!/kalisa/i.test(shown.text), 'the caller\'s words leaked into Ikiganiro');
  step('Ikiganiro shows only Umvikana\'s replies');
  const heard = '(not shown)';

  await page.waitForTimeout(2500);
  await page.screenshot({ path: path.join(OUT, 'umvikana-desktop.png'), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: path.join(OUT, 'umvikana-mobile.png'), fullPage: true });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  assert.ok(overflow <= 1, `horizontal overflow at 390px: ${overflow}px`);
  step('screenshots, no horizontal overflow at 390px');
  await page.setViewportSize({ width: 1440, height: 1000 });

  await page.click('#run');                         // hang up
  await page.waitForFunction(() => document.querySelector('#live-badge').textContent === 'GUHAGARARA', {}, { timeout: 10000 });
  step('conversation ended cleanly');

  assert.deepEqual(errors, [], `browser errors: ${errors.join(' | ')}`);
  step('no javascript errors');

  Object.assign(report, { greeting, heard, reply });
  fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify(report, null, 2));
  await browser.close();
  console.log(`\nPASS: ${report.steps.length} checks — artifacts in ${OUT}`);
})().catch(error => { console.error(`\nFAIL: ${error.message}`); process.exit(1); });
