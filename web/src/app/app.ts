import { HttpErrorResponse } from '@angular/common/http';
import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs';

import { clauseLines, segmentAnswer } from './answer-format';
import { ApiService } from './api.service';
import { AskResponse, ClauseLine, Source } from './models';

const EXAMPLES = [
  'How long is a yellow card?',
  '¿Se puede placar a un jugador que está en el aire?',
  'What is a 50:22?',
  '¿Cuánto dura un partido de rugby 7?',
  'What happens if the kick-off does not reach the 10-metre line?',
  '¿Qué es un crocodile roll?',
];

const OFF_TOPIC = ['Who won the 2023 Rugby World Cup?', '¿Cuándo hay fuera de juego en el fútbol?'];

@Component({
  selector: 'app-root',
  imports: [FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App implements OnInit {
  private readonly api = inject(ApiService);

  protected readonly examples = EXAMPLES;
  protected readonly offTopic = OFF_TOPIC;

  protected readonly question = signal('');
  protected readonly loading = signal(false);
  protected readonly elapsed = signal(0);
  protected readonly result = signal<AskResponse | null>(null);
  protected readonly error = signal<string | null>(null);
  protected readonly history = signal<AskResponse[]>([]);
  protected readonly model = signal<string | null>(null);
  protected readonly backendUp = signal<boolean | null>(null);
  protected readonly highlighted = signal<string | null>(null);
  protected readonly showAll = signal(false);

  protected readonly segments = computed(() => {
    const r = this.result();
    if (!r) return [];
    const known = new Set(r.sources.flatMap((s) => s.refs));
    return segmentAnswer(r.answer, known);
  });

  protected readonly visibleSources = computed(() => {
    const r = this.result();
    if (!r) return [];
    const cited = r.sources.filter((s) => s.cited.length);
    return this.showAll() || !cited.length ? r.sources : cited;
  });

  private timer?: ReturnType<typeof setInterval>;

  ngOnInit(): void {
    this.api.health().subscribe({
      next: (h) => {
        this.model.set(h.model);
        this.backendUp.set(true);
      },
      error: () => this.backendUp.set(false),
    });
  }

  ask(text = this.question()): void {
    const question = text.trim();
    if (question.length < 3 || this.loading()) return;

    this.question.set(question);
    this.loading.set(true);
    this.error.set(null);
    this.result.set(null);
    this.highlighted.set(null);
    this.showAll.set(false);
    this.startTimer();

    this.api
      .ask(question)
      .pipe(finalize(() => this.stopTimer()))
      .subscribe({
        next: (res) => {
          this.result.set(res);
          this.history.update((items) =>
            [res, ...items.filter((i) => i.question !== res.question)].slice(0, 8),
          );
        },
        error: (err: HttpErrorResponse) => this.error.set(this.describeError(err)),
      });
  }

  show(item: AskResponse): void {
    this.question.set(item.question);
    this.result.set(item);
    this.error.set(null);
    this.highlighted.set(null);
  }

  focusCitation(ref: string): void {
    this.highlighted.set(ref);
    const source = this.result()?.sources.find((s) => s.refs.includes(ref));
    if (source && !source.cited.length) this.showAll.set(true);
    setTimeout(() =>
      document
        .getElementById(this.anchor(ref))
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' }),
    );
  }

  protected lines(source: Source): ClauseLine[] {
    return clauseLines(source);
  }

  protected anchor(ref: string): string {
    return 'clause-' + ref.replace(/[^\w]+/g, '-');
  }

  protected retrieverLabel(source: Source): string {
    return Object.entries(source.retrievers)
      .map(([name, rank]) => `${name} #${rank}`)
      .join(' · ');
  }

  onKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      this.ask();
    }
  }

  private startTimer(): void {
    const start = Date.now();
    this.elapsed.set(0);
    this.timer = setInterval(() => this.elapsed.set(Math.floor((Date.now() - start) / 1000)), 1000);
  }

  private stopTimer(): void {
    clearInterval(this.timer);
    this.loading.set(false);
  }

  private describeError(err: HttpErrorResponse): string {
    if (err.status === 0 || err.status === 504) {
      return 'Cannot reach the API. Start it with: uvicorn rugby_rag.api:app --reload';
    }
    const detail = typeof err.error?.detail === 'string' ? err.error.detail : err.message;
    return `The API returned an error (${err.status}): ${detail}`;
  }
}
