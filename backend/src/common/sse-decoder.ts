import { StringDecoder } from 'string_decoder';

export type ParsedSseEvent = { event?: string; data: any };

export class SseDecoder {
  private buffer = '';
  private readonly decoder = new StringDecoder('utf8');

  push(chunk: Buffer | string): ParsedSseEvent[] {
    this.buffer += typeof chunk === 'string' ? chunk : this.decoder.write(chunk);
    const events: ParsedSseEvent[] = [];
    while (true) {
      const match = /\r?\n\r?\n/.exec(this.buffer);
      if (!match || match.index === undefined) break;
      const block = this.buffer.slice(0, match.index);
      this.buffer = this.buffer.slice(match.index + match[0].length);
      const dataLines: string[] = [];
      let event: string | undefined;
      for (const rawLine of block.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (line.startsWith('event:')) event = line.slice(6).trim();
        if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) continue;
      try {
        events.push({ event, data: JSON.parse(dataLines.join('\n')) });
      } catch {
        events.push({ event, data: dataLines.join('\n') });
      }
    }
    return events;
  }
}
