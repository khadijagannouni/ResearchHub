import { test, expect } from '@playwright/test'


const RUN_ID = process.env.RESEARCHHUB_E2E_RUN_ID

const PASSWORD = 'ResearchHub-browser-test-2026'

if (!RUN_ID || !/^[a-f0-9]{32}$/.test(RUN_ID)) {
  throw new Error(
    'Run browser tests through scripts/test_frontend.sh'
  )
}


function testEmail(suffix) {
  return `e2e-${RUN_ID}-${suffix}@example.com`
}


async function register(page, suffix) {

  const email = testEmail(suffix)

  await page.goto('/')

  await page.getByRole('button', {
    name: 'Enter ResearchHub',
    exact: true,
  }).click()

  await expect(page).toHaveURL(/\/auth$/)

  await page.getByRole('button', {
    name: 'Create an account',
    exact: true,
  }).click()

  await page.getByLabel('Full name').fill(
    'Browser Test Researcher'
  )

  await page.locator('input[type="email"]').fill(email)

  await page.locator(
    'input[autocomplete="new-password"]'
  ).fill(PASSWORD)

  await page.getByRole('button', {
    name: 'Create my account',
    exact: true,
  }).click()

  await expect(
    page.getByRole('button', {
      name: 'Skip for now',
      exact: true,
    })
  ).toBeVisible()

  return email
}


async function onboard(page, interests = []) {

  if (!interests.length) {

    await page.getByRole('button', {
      name: 'Skip for now',
      exact: true,
    }).click()

  } else {

    for (const interest of interests) {

      await page.getByLabel(
        'Add your own interest'
      ).fill(interest)

      await page.getByRole('button', {
        name: 'Add',
        exact: true,
      }).click()
    }

    await page.getByRole('button', {
      name: 'Continue to dashboard',
      exact: true,
    }).click()
  }

  await expect(page).toHaveURL(/\/app$/)

  await expect(
    page.getByRole('heading', {
      name: 'Recommended publications',
      exact: true,
    })
  ).toBeVisible()

  await expect(
    page.locator('.ws-paper')
  ).toHaveCount(10)
}


async function navigate(page, name) {

  await page.getByRole('navigation', {
    name: 'Main navigation',
  }).getByRole('button', {
    name,
    exact: true,
  }).click()
}


async function searchPublications(page, query) {

  await navigate(page, 'Explore')

  const search = page.locator(
    '.ws-search-form input'
  )

  await search.fill(query)

  await page.locator(
    '.ws-search-form'
  ).getByRole('button', {
    name: 'Search',
    exact: true,
  }).click()

  await expect(
    page.locator('.ws-result-meta')
  ).toContainText(query)

  await expect(
    page.locator('.ws-paper').first()
  ).toBeVisible()
}


async function openFirstPaper(page) {

  await page.locator(
    '.ws-paper-title'
  ).first().click()

  const dialog = page.getByRole('dialog')

  await expect(dialog).toBeVisible()

  await expect(
    dialog.getByRole('heading', {
      name: 'Abstract',
      exact: true,
    })
  ).toBeVisible()

  return dialog
}


/* ========================================
   TEST 1 — PUBLIC LANDING AND AUTH
   ======================================== */

test('Public landing page and authentication navigation', async ({ page }) => {

  await page.goto('/')

  await expect(
    page.getByRole('heading', {
      name: 'ResearchHub.',
      exact: true,
    })
  ).toBeVisible()

  await expect(
    page.locator('.landing-art svg')
  ).toBeVisible()

  await page.getByRole('button', {
    name: 'Enter ResearchHub',
    exact: true,
  }).click()

  await expect(page).toHaveURL(/\/auth$/)

  await expect(
    page.getByRole('button', {
      name: 'Sign in',
      exact: true,
    })
  ).toBeVisible()

  await page.getByRole('button', {
    name: 'Back to ResearchHub',
    exact: true,
  }).click()

  await expect(
    page.getByRole('button', {
      name: 'Enter ResearchHub',
      exact: true,
    })
  ).toBeVisible()
})


/* ========================================
   TEST 2 — COMPLETE RESEARCHER JOURNEY
   ======================================== */

test('Registration, onboarding, recommendations and persistent library', async ({ page }) => {

  const email = await register(
    page,
    'journey'
  )

  await onboard(page, [
    'machine learning',
    'neural networks',
  ])

  await expect(
    page.locator('.ws-hero-profile')
  ).toContainText('machine learning')

  for (const [label, strategy] of [
    ['Diversity', 'diversity'],
    ['Discovery', 'discovery'],
    ['Historical popularity', 'topic_popularity'],
    ['For you', 'optimized_hybrid'],
  ]) {

    const responsePromise = page.waitForResponse(
      response => {

        const url = new URL(response.url())

        return (
          url.pathname === '/api/recommendations' &&
          url.searchParams.get('strategy') === strategy &&
          response.request().method() === 'GET'
        )
      }
    )

    const button = page.locator(
      '.ws-strategies'
    ).getByRole('button', {
      name: label,
      exact: true,
    })

    await button.click()

    const response = await responsePromise

    expect(response.status()).toBe(200)

    const result = await response.json()

    expect(result.recommendation_count).toBe(10)

    expect(result.requested_strategy).toBe(strategy)

    await expect(button).toHaveAttribute(
      'aria-pressed',
      'true'
    )

    await expect(
      page.locator('.ws-paper')
    ).toHaveCount(10)
  }

  const firstCard = page.locator('.ws-paper').first()

  await firstCard.locator(
    '.ws-explanation summary'
  ).click()

  await expect(
    firstCard.locator('.ws-explanation-body')
  ).toBeVisible()

  await expect(
    firstCard.locator('.ws-model-legend')
  ).toBeVisible()

  await firstCard.locator(
    '.ws-model-option'
  ).first().click()

  const title = await firstCard.locator(
    '.ws-paper-title'
  ).innerText()

  const dialog = await openFirstPaper(page)

  await dialog.getByRole('button', {
    name: 'Save publication',
    exact: true,
  }).click()

  await expect(
    dialog.getByRole('button', {
      name: 'Saved',
      exact: true,
    })
  ).toHaveAttribute('aria-pressed', 'true')

  await dialog.getByRole('button', {
    name: 'Select for research',
    exact: true,
  }).click()

  await expect(
    dialog.getByRole('button', {
      name: 'Selected',
      exact: true,
    })
  ).toHaveAttribute('aria-pressed', 'true')

  await dialog.getByRole('button', {
    name: 'Mark as read',
    exact: true,
  }).click()

  await expect(
    dialog.getByRole('button', {
      name: 'Read',
      exact: true,
    })
  ).toHaveAttribute('aria-pressed', 'true')

  await dialog.getByRole('button', {
    name: 'Close publication',
    exact: true,
  }).click()

  await expect(dialog).toHaveCount(0)

  await expect(
    page.locator('.ws-paper')
  ).toHaveCount(10)

  await expect(
    page.getByRole('button', {
      name: title,
      exact: true,
    })
  ).toHaveCount(0)

  await navigate(page, 'My library')

  await expect(
    page.getByRole('button', {
      name: title,
      exact: true,
    })
  ).toBeVisible()

  for (const tab of [
    'Saved',
    'Selected',
    'Read',
  ]) {

    await page.locator(
      '.ws-strategies'
    ).getByRole('button', {
      name: tab,
      exact: true,
    }).click()

    await expect(
      page.getByRole('button', {
        name: title,
        exact: true,
      })
    ).toBeVisible()
  }

  await page.reload()

  await expect(
    page.locator('.ws-sidebar')
  ).toBeVisible()

  await page.getByRole('button', {
    name: 'Sign out',
    exact: true,
  }).click()

  await expect(
    page.locator('input[type="email"]')
  ).toBeVisible()

  await page.locator(
    'input[type="email"]'
  ).fill(email)

  await page.locator(
    'input[autocomplete="current-password"]'
  ).fill(PASSWORD)

  await page.getByRole('button', {
    name: 'Sign in',
    exact: true,
  }).click()

  await expect(
    page.locator('.ws-sidebar')
  ).toBeVisible()

  await navigate(page, 'My library')

  await expect(
    page.getByRole('button', {
      name: title,
      exact: true,
    })
  ).toBeVisible()
})


/* ========================================
   TEST 3 — SEARCH AND RESEARCH TAXONOMY
   ======================================== */

test('Publication search and interactive research taxonomy', async ({ page }) => {

  await register(page, 'taxonomy')

  await onboard(page, ['bioinformatics'])

  await searchPublications(
    page,
    'protein'
  )

  await navigate(page, 'Research topics')

  await expect(
    page.getByRole('heading', {
      name: 'A map of scientific knowledge.',
      exact: true,
    })
  ).toBeVisible()

  await expect(
    page.locator('.tax-domain-node')
  ).toHaveCount(6)

  await page.locator(
    '.tax-domain-node'
  ).first().click()

  const selectedDomain = (
    await page.locator(
      '.tax-domain-node.active strong'
    ).innerText()
  ).trim()

  const selectedTopicButton = page.locator(
    '.tax-topic-item'
  ).nth(1)

  const selectedTopic = (
    await selectedTopicButton.innerText()
  ).trim()

  await selectedTopicButton.click()

  await expect(
    page.locator('.tax-publication-count small')
  ).toHaveText(selectedTopic)

  await expect(
    page.locator('.tax-publication-count strong')
  ).toHaveText(/^[\d,]+$/)

  const matchingCount = Number(
    (
      await page.locator(
        '.tax-publication-count strong'
      ).innerText()
    ).replaceAll(',', '')
  )

  await page.getByRole('button', {
    name: 'Browse publications',
    exact: true,
  }).click()

  await expect(
    page.getByLabel('Research domain')
  ).toHaveValue(selectedDomain)

  await expect(
    page.locator('.ws-filter-panel').getByLabel('Research topic')
  ).toHaveValue(selectedTopic)

  await expect(
    page.locator('.ws-result-meta strong')
  ).toHaveText(
    `${matchingCount.toLocaleString('en-US')} publications`
  )
})


/* ========================================
   TEST 4 — COLD-START PERSONALIZATION
   ======================================== */

test('Skipped onboarding uses a historical popularity fallback', async ({ page }) => {

  await register(page, 'coldstart')

  await onboard(page)

  await expect(
    page.locator('.ws-information')
  ).toContainText('historical popularity')

  await expect(
    page.locator('.ws-paper')
  ).toHaveCount(10)

  const card = page.locator('.ws-paper').first()

  await card.locator(
    '.ws-explanation summary'
  ).click()

  await expect(
    card.locator('.ws-explanation-body')
  ).toBeVisible()

  await expect(
    card.locator('.ws-model-section')
  ).toHaveCount(0)
})


/* ========================================
   TEST 5 — PUBLICATION ACCESS UI

   External lookup and article responses
   are mocked for deterministic testing.
   All other application APIs are real.
   ======================================== */

test('Publication metadata, reading links and article reader', async ({ page }) => {

  await register(page, 'reading')

  await onboard(page, ['systems biology'])

  await searchPublications(
    page,
    'Escherichia coli'
  )

  const dialog = await openFirstPaper(page)

  const title = await dialog.locator(
    '#publication-title'
  ).innerText()

  const metadata = {
    status: 'matched',
    title,
    authors: 'Example Researcher',
    year: 2020,
    journal: 'Test Journal',
    doi: '10.1234/test',
    publisher_url: 'https://doi.org/10.1234/test',
    repository_url: 'https://example.org/article',
    free_full_text_url: 'https://example.org/article',
    pdf_url: 'https://example.org/paper.pdf',
    pmcid: 'PMC12345',
    reader_candidate: true,
    license: 'CC BY 4.0',
    metadata_source: 'Europe PMC test fixture',
    match_method: 'exact_normalized_title',
    access_status: 'free_copy_found',
    unpaywall_checked: false,
    warnings: [],
  }

  await page.route(
    '**/api/publications/*/access',
    route => route.fulfill({
      status: 200,
      json: metadata,
    })
  )

  await page.route(
    '**/api/publications/*/full-text',
    route => route.fulfill({
      status: 200,
      json: {
        status: 'available',
        title,
        authors: metadata.authors,
        year: metadata.year,
        journal: metadata.journal,
        doi: metadata.doi,
        license_url:
          'https://creativecommons.org/licenses/by/4.0/',
        attribution: 'Synthetic test fixture',
        source_url: metadata.repository_url,
        notice: 'Synthetic article reader test',
        blocks: [
          {
            kind: 'heading',
            text: 'Introduction',
          },
          {
            kind: 'paragraph',
            text: 'Example article text for browser testing.',
          },
          {
            kind: 'heading',
            text: 'Methods',
          },
          {
            kind: 'paragraph',
            text: 'Example methods for the test fixture.',
          },
        ],
      },
    })
  )

  await dialog.getByRole('button', {
    name: 'Find full paper',
    exact: true,
  }).click()

  await expect(
    dialog.locator('.publication-metadata')
  ).toContainText('Example Researcher')

  await expect(
    dialog.getByRole('link', {
      name: 'Open PDF',
      exact: true,
    })
  ).toHaveAttribute(
    'href',
    metadata.pdf_url
  )

  await expect(
    dialog.getByRole('link', {
      name: 'Original publisher',
      exact: true,
    })
  ).toHaveAttribute(
    'href',
    metadata.publisher_url
  )

  await dialog.getByRole('button', {
    name: 'Read article in ResearchHub',
    exact: true,
  }).click()

  await expect(
    dialog.locator('.publication-reader')
  ).toBeVisible()

  await expect(
    dialog.locator('.publication-reader-body')
  ).toContainText(
    'Example methods for the test fixture.'
  )

  await dialog.getByRole('button', {
    name: 'Close reader',
    exact: true,
  }).click()

  await expect(
    dialog.locator('.publication-reader')
  ).toHaveCount(0)

  await expect(
    dialog.getByRole('heading', {
      name: 'Abstract',
      exact: true,
    })
  ).toBeVisible()
})


/* ========================================
   TEST 6 — MOBILE LAYOUT
   ======================================== */

test('Mobile landing page and accessible workspace navigation', async ({ page }) => {

  await page.setViewportSize({
    width: 390,
    height: 844,
  })

  await page.goto('/')

  await expect(
    page.getByRole('heading', {
      name: 'ResearchHub.',
      exact: true,
    })
  ).toBeVisible()

  await expect(
    page.getByRole('button', {
      name: 'Enter ResearchHub',
      exact: true,
    })
  ).toBeVisible()

  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth
        <= window.innerWidth + 1
    )
  ).toBe(true)

  await register(page, 'mobile')

  await onboard(page, ['machine learning'])

  await expect(
    page.locator('.ws-sidebar')
  ).toBeVisible()

  await navigate(page, 'Explore')

  await expect(
    page.locator('.ws-search-form')
  ).toBeVisible()

  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth
        <= window.innerWidth + 1
    )
  ).toBe(true)

  await navigate(page, 'Research topics')

  await expect(
    page.locator('.tax-domain-node')
  ).toHaveCount(6)

  await navigate(page, 'My library')

  await expect(
    page.getByRole('heading', {
      name: 'My library.',
      exact: true,
    })
  ).toBeVisible()
})
