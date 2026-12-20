// Draw the same harbour for training and the switch experiment. One canvas
// pixel stays one colour at any display size.
export function drawHarbour(canvas, night, lit) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  function rect(x, y, w, h, colour) {
    ctx.fillStyle = colour;
    ctx.fillRect(x, y, w, h);
  }
  const sky = night ? '#312f56' : '#ffb99e';
  const water = night ? '#313d71' : '#577f9f';
  const pale = night ? '#ffefa9' : '#fff1c4';
  const shore = night ? '#22243e' : '#333b56';
  rect(0, 0, 160, 44, sky);
  rect(0, 20, 160, 9, night ? '#484173' : '#ffce9f');
  rect(0, 25, 160, 4, night ? '#605084' : '#ffdcad');
  for (let i = -6; i <= 6; i++) {
    const span = Math.round(Math.sqrt(38 - i * i));
    rect(31 - span, 13 + i, span * 2, 1, pale);
    if (night) rect(34 - span, 11 + i, span * 2, 1, sky);
  }
  if (night) {
    for (let i = 1; i <= 38; i++) rect((i * 67) % 159, (i * i * 7) % 19, 1, 1, '#eed4c5');
  } else {
    for (const [x, y] of [[9, 14], [48, 9], [66, 17], [139, 7]]) {
      rect(x, y, 15, 2, '#ffe4c9');
      rect(x + 5, y - 2, 6, 2, '#ffe4c9');
    }
    for (const [x, y] of [[78, 10], [86, 7], [72, 13]]) {
      rect(x, y, 2, 1, shore);
      rect(x + 2, y + 1, 1, 1, shore);
      rect(x + 3, y, 2, 1, shore);
    }
  }
  for (let x = 0; x < 160; x += 2) {
    const ridge = Math.round(4 * Math.sin(x / 11) + 2 * Math.cos(x / 5));
    rect(x, 26 + ridge, 2, 8, night ? '#36355d' : '#998099');
  }
  rect(0, 29, 160, 15, water);
  for (let y = 30; y < 44; y += 2) {
    for (let x = (y * 7) % 13; x < 160; x += 18) rect(x, y, (x + y) % 7 + 2, 1, night ? '#59618b' : '#82a0b2');
    rect(24 + (y * 3) % 8, y, (44 - y) / 2 + 2, 1, night ? '#b0a2aa' : '#ffdfae');
  }
  for (let x = 76; x < 160; x += 2) {
    const y = Math.floor(25 + Math.max(0, 116 - x) * .42 + 2 * Math.sin(x / 7));
    rect(x, y, 2, 44 - y, shore);
    rect(x, y, 2, 2, night ? '#525871' : '#70836d');
  }
  if (lit) {
    for (let x = 41; x < 116; x++) {
      const height = Math.floor((116 - x) / 7);
      rect(x, 10 - height, 1, height * 2 + 1, '#ffe09680');
    }
  }
  const red = night ? '#bc514c' : '#c94c41';
  for (let y = 13; y <= 29; y++) {
    const half = y < 20 ? 4 : 5;
    rect(118 - half, y, 2 * half, 1, y >= 17 && y <= 21 ? red : '#fff0cf');
    rect(118 + half - 2, y, 2, 1, '#332b5038');
  }
  rect(117, 25, 2, 5, shore);
  rect(116, 18, 2, 2, shore);
  rect(112, 12, 12, 2, shore);
  rect(114, 7, 8, 5, shore);
  rect(115, 8, 6, 4, lit ? '#fff697' : '#8093a2');
  rect(118, 8, 1, 4, shore);
  rect(113, 6, 10, 2, red);
  rect(115, 4, 6, 2, red);
  rect(117, 2, 2, 2, shore);
  rect(128, 20, 12, 6, '#fff1ca');
  rect(126, 18, 16, 3, red);
  rect(128, 16, 12, 2, red);
  rect(130, 22, 2, 4, shore);
  rect(135, 22, 3, 2, shore);
  for (const [x, y] of [[143, 14], [152, 9], [148, 16], [157, 15]]) {
    for (let i = 0; i < 12; i++) {
      const radius = Math.floor(i / 3);
      rect(x - radius, y + i, 1 + 2 * radius, 1, shore);
    }
    rect(x, y + 11, 1, 7, shore);
  }
}
