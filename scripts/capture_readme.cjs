const assert = require('node:assert/strict');
const { mkdir } = require('node:fs/promises');
const { chromium } = require('playwright');

async function capture() {
  await mkdir('readme-captures', { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true });
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    await context.route('**/*', route => {
      const { hostname } = new URL(route.request().url());
      return hostname === '127.0.0.1' ? route.continue() : route.abort();
    });
    const page = await context.newPage();
    await page.goto('http://127.0.0.1:8501', { waitUntil: 'domcontentloaded' });
    await page.getByRole('button', { name: '인필드 플라이가 뭐야?', exact: true }).click();
    await page.getByText('근거 1건', { exact: true }).waitFor();
    await page.getByText('근거 자료 1건', { exact: true }).click();
    await page.getByText('야구 규칙 5.09(a)(5) · 시연용 근거', { exact: true }).last().waitFor();
    await page.screenshot({ path: 'readme-captures/glove-rule-chat.png', animations: 'disabled' });

    await page.getByRole('tab', { name: '구단', exact: true }).click();
    await page.locator('.tw-club-name').waitFor();
    assert.ok((await page.locator('.tw-club-name').textContent()).trim());
    await page.screenshot({ path: 'readme-captures/glove-club-view.png', animations: 'disabled' });
  } finally {
    await browser.close();
  }
}

capture().catch(error => { console.error(error); process.exitCode = 1; });
