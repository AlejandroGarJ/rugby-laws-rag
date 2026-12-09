import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { App } from './app';
import { clauseLines, segmentAnswer } from './answer-format';
import { AskResponse, Source } from './models';

const CARDS: Source = {
  citation: '9.29–9.30',
  refs: ['9.29', '9.30'],
  title: 'Law 9 · Foul play › Yellow and red cards',
  page: 60,
  text: '9.29 Suspended for 10 minutes.\n9.30 Sent off.',
  url: 'https://example.org/laws.pdf#page=60',
  cited: ['9.29'],
  rank: 1,
  retrievers: { vector: 1, keyword: 2 },
};

const OTHER: Source = {
  ...CARDS,
  refs: ['9.1'],
  citation: '9.1',
  text: '9.1 Obstruction.',
  cited: [],
  rank: 2,
};

const RESPONSE: AskResponse = {
  question: 'How long is a yellow card?',
  answer: '**Ten minutes** [9.29]. See also [Law 14.1].',
  abstained: false,
  citations: ['9.29'],
  sources: [CARDS, OTHER],
  search_query: 'How long is a yellow card?',
  model: 'openai/gpt-oss-120b',
  latency_s: 1.4,
  timings: {},
};

describe('answer formatting', () => {
  it('splits text, bold and citations', () => {
    const segments = segmentAnswer('A **b** [9.29, 9.30] [Law 7.1]', new Set(['9.29', '9.30']));
    expect(segments).toEqual([
      { kind: 'text', text: 'A ' },
      { kind: 'bold', text: 'b' },
      { kind: 'text', text: ' ' },
      { kind: 'cite', ref: '9.29', known: true },
      { kind: 'cite', ref: '9.30', known: true },
      { kind: 'text', text: ' ' },
      { kind: 'cite', ref: '7.1', known: false },
    ]);
  });

  it('splits a chunk into its clauses', () => {
    expect(clauseLines(CARDS)).toEqual([
      { ref: '9.29', text: 'Suspended for 10 minutes.' },
      { ref: '9.30', text: 'Sent off.' },
    ]);
  });
});

describe('App', () => {
  let http: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    http = TestBed.inject(HttpTestingController);
  });

  it('shows the model from the health check', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    http
      .expectOne('/api/health')
      .flush({ status: 'ok', model: 'openai/gpt-oss-120b', collection: 'x', chunks: '1' });
    await fixture.whenStable();
    expect(fixture.nativeElement.querySelector('.top__meta').textContent).toContain('gpt-oss-120b');
  });

  it('renders the answer with clickable citations and only the cited sources', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    http.expectOne('/api/health').flush({ status: 'ok', model: 'm', collection: 'x', chunks: '1' });

    fixture.componentInstance['ask']('How long is a yellow card?');
    const req = http.expectOne('/api/ask');
    expect(req.request.body).toEqual({ question: 'How long is a yellow card?' });
    req.flush(RESPONSE);
    await fixture.whenStable();

    const el: HTMLElement = fixture.nativeElement;
    expect(el.querySelector('.answer__text strong')?.textContent?.trim()).toBe('Ten minutes');
    expect(el.querySelector('button.cite')?.textContent?.trim()).toBe('9.29');
    expect(el.querySelector('.cite--unknown')?.textContent?.trim()).toBe('14.1');
    expect(el.querySelectorAll('.source').length).toBe(1);
    expect(el.querySelector('.source .hit')?.textContent).toContain('Suspended for 10 minutes.');
    expect(el.querySelector('.source__meta')?.textContent).toContain('vector #1 · keyword #2');
  });

  it('shows a helpful message when the API is down', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    http.expectOne('/api/health').error(new ProgressEvent('error'));
    fixture.componentInstance['ask']('How long is a yellow card?');
    http.expectOne('/api/ask').error(new ProgressEvent('error'));
    await fixture.whenStable();
    expect(fixture.nativeElement.querySelector('.card--error').textContent).toContain('uvicorn');
  });
});
