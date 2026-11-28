const assert = require('node:assert/strict');
const { mkdir } = require('node:fs/promises');
const { chromium } = require('playwright');

async function capture() {
  await mkdir('readme-captures', { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true });
  let page;
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    await context.route('**/*', route => {
      const { hostname } = new URL(route.request().url());
      return hostname === '127.0.0.1' ? route.continue() : route.abort();
    });
    page = await context.newPage();
    page.setDefaultTimeout(15000);
    await page.goto('http://127.0.0.1:8501', { waitUntil: 'domcontentloaded' });
    await page.getByText('● 준비됨').waitFor();
    await page.getByRole('button', { name: '인필드 플라이가 뭐야?', exact: true }).click();
    await page.getByText('수비가 공을 일부러 떨어뜨려', { exact: false }).waitFor();
    await page.locator('summary').filter({ hasText: '근거 자료 1건' }).click();
    await page.getByText('야구 규칙 5.09(a)(5) · 시연용 근거', { exact: false }).last().waitFor();
    await page.screenshot({ path: 'readme-captures/glove-rule-chat.png', animations: 'disabled' });

    await page.getByRole('tab', { name: '구단', exact: true }).click();
    await page.locator('.tw-club-name').waitFor();
    assert.ok((await page.locator('.tw-club-name').textContent()).trim());
    await page.screenshot({ path: 'readme-captures/glove-club-view.png', animations: 'disabled' });
  } catch (error) {
    if (page) console.error(await page.locator('body').innerText({ timeout: 3000 }).catch(() => ''));
    throw error;
  } finally {
    await browser.close();
  }
}

capture().catch(error => { console.error(error); process.exitCode = 1; });
