/** The setup page: show this device's address and tell it the truth about
 *  whether it is actually ready to use the microphone. */
const $ = id => document.getElementById(id);

$('address').textContent = location.origin;

$('copy-address').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(location.origin);
    $('announcement').textContent = 'Address copied';
    $('copy-address').textContent = 'Copied';
    setTimeout(() => { $('copy-address').textContent = 'Copy'; }, 1600);
  } catch {
    $('announcement').textContent = 'Copying was blocked; select the address by hand.';
  }
});

function report(state, title, detail) {
  $('ready').dataset.state = state;
  $('ready-title').textContent = title;
  $('ready-detail').textContent = detail;
}

// isSecureContext is exactly the condition getUserMedia requires, so it answers
// "will the microphone work here" without asking for permission first.
if (location.protocol === 'https:' && isSecureContext) {
  report('ready', 'This device is ready.',
    'The connection is trusted and the microphone is allowed. Step 1 is already done here.');
  $('test-mic').hidden = false;
} else if (location.hostname === '127.0.0.1' || location.hostname === 'localhost') {
  report('ready', 'This is the host machine.',
    'Local addresses are always trusted. Other devices on the network need step 1 below.');
  $('test-mic').hidden = false;
} else if (location.protocol === 'http:') {
  report('blocked', 'The microphone cannot work here.',
    'This page was loaded over plain http, which browsers never treat as secure. '
    + 'Open the same address with https:// instead.');
} else {
  report('warn', 'The certificate is not trusted yet.',
    'The connection is encrypted but the browser does not trust it, so the microphone stays blocked. Finish step 1, then reload.');
}

$('test-mic').addEventListener('click', async () => {
  $('test-mic').disabled = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach(track => track.stop());   // release it immediately
    report('ready', 'Microphone works on this device.', 'Nothing else to set up — open Umvikana below.');
  } catch (error) {
    report('warn', 'The microphone was not granted.',
      error.name === 'NotAllowedError'
        ? 'The browser blocked it. Allow microphone access for this address and try again.'
        : `The browser reported: ${error.name}.`);
  } finally {
    $('test-mic').disabled = false;
  }
});

// Tell the user about the passcode only when one is actually set.
fetch('/api/health', { cache: 'no-store' })
  .then(response => response.json())
  .then(health => { if (health?.lan?.passcode) $('passcode-note').hidden = false; })
  .catch(() => {});
