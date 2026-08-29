import { HttpService } from '@nestjs/axios';
import { HttpException, HttpStatus, Injectable } from '@nestjs/common';
import type { Response } from 'express';
import { Observable } from 'rxjs';
import { createHash } from 'crypto';
import { SseDecoder } from '../common/sse-decoder';
import { FileReferenceService } from '../data/file-reference.service';
import { ChatService } from './chat.service';

type ClientBinding = { slotId: string; fileId: string };
type StoredToolEvent = {
  id: string;
  kind: string;
  status: 'running' | 'success' | 'error';
  title: string;
  result?: any;
};
type RunTranscript = { text: string; tools: StoredToolEvent[]; error: string };

const TOOL_TITLES: Record<string, { running: string; done: string }> = {
  search_relevant_models: { running: '正在检索地理模型库...', done: '模型库检索完成' },
  search_most_model: { running: '正在推荐最合适的模型...', done: '模型推荐完成' },
  get_model_details: { running: '正在读取模型工作流详情...', done: '模型工作流详情读取完成' },
};

@Injectable()
export class AgentRunService {
  constructor(
    private readonly http: HttpService,
    private readonly chat: ChatService,
    private readonly files: FileReferenceService,
  ) {}

  private get baseUrl(): string {
    const value = process.env.agentUrl;
    if (!value) throw new HttpException('智能体服务地址未配置', HttpStatus.INTERNAL_SERVER_ERROR);
    return value.replace(/\/$/, '');
  }

  private get headers(): Record<string, string> {
    const token = process.env.AGENT_INTERNAL_TOKEN;
    if (!token) throw new HttpException('智能体内部令牌未配置', HttpStatus.INTERNAL_SERVER_ERROR);
    return { 'X-Agent-Token': token };
  }

  // 创建并激活一个新的Agent执行任务，将其与指定的会话关联，并返回任务的详细信息。
  async createAndActivate(sessionId: string, userId: string, query: string): Promise<any> {
    if (!query?.trim()) throw new HttpException('查询不能为空', HttpStatus.BAD_REQUEST);
    const session = await this.chat.requireOwnedSession(sessionId, userId);
    const currentRevision = Number(session.stateRevision || 0);
    const oldRunId = session.activeRunId;

    // 创建一个新的Agent执行任务
    const response = await this.http.axiosRef.post(
      `${this.baseUrl}/runs`,
      {
        session_id: sessionId,
        user_id: userId,
        input_snapshot: {
          query: query.trim(),
        },
        session_snapshot: {
          revision: currentRevision + 1,
          context: session.context || {},
          task_spec: session.taskSpec || {},
          recommended_model: session.recommendedModel || {},
          model_contract: session.modelContract || {},
        },
      },
      { headers: this.headers },
    );

    // 从响应中提取新创建的Agent执行任务的详细信息，并将其设置为当前会话的 activeRunId，同时重置相关的工作流状态和产物信息。
    const run = response.data;
    try {
      await this.chat.activateRun(sessionId, userId, run._id, currentRevision);
    } catch (error) {
      await this.stopQuietly(run._id, 'stale');
      throw error;
    }
    if (oldRunId && oldRunId !== run._id) {
      await this.stopQuietly(oldRunId, 'stale');
    }
    await this.chat.saveMessage(sessionId, 'user', query.trim());
    return run;
  }

  async createAndStart(sessionId: string, userId: string, query: string): Promise<any> {
    const run = await this.createAndActivate(sessionId, userId, query);
    await this.http.axiosRef.post(
      `${this.baseUrl}/runs/${run._id}/start`,
      {},
      { headers: this.headers },
    );
    return run;
  }

  // 启动一个新的 Run，并将其流式输出到客户端响应中，同时捕获并持久化 Run 的执行过程。
  async streamNewRun(sessionId: string, userId: string, query: string, response: Response): Promise<void> {
    const run = await this.createAndActivate(sessionId, userId, query);
    const transcript: RunTranscript = { text: '', tools: [], error: '' };
    let persisted = false;
    try {
      await this.pipeStream(
        `${this.baseUrl}/runs/${run._id}/start/stream`,
        {},
        response,
        (event) => this.captureTranscriptEvent(transcript, event),
        async () => {
          await this.persistTranscript(sessionId, transcript);
          persisted = true;
        },
      );
    } finally {
      if (!persisted) await this.persistTranscript(sessionId, transcript);
    }
  }

  async startDataScan(
    sessionId: string,
    runId: string,
    userId: string,
    requestedBindings: ClientBinding[],
  ): Promise<any> {
    const session = await this.requireActiveRun(sessionId, runId, userId);
    const bindings = await this.files.resolveBindings(
      sessionId,
      userId,
      requestedBindings,
      session.modelContract,
    );
    const result = await this.http.axiosRef.post(
      `${this.baseUrl}/runs/${runId}/data-scan`,
      {
        expected_session_revision: session.stateRevision,
        bindings,
        parameter_profiles_by_slot: this.parameterProfiles(session.modelContract, session.context),
      },
      { headers: this.headers },
    );
    return result.data;
  }

  /**
   * 流式处理数据扫描
   */
  async streamDataScan(
    sessionId: string,
    runId: string,
    userId: string,
    requestedBindings: ClientBinding[],
    response: Response,
  ): Promise<void> {
    const session = await this.requireActiveRun(sessionId, runId, userId);
    const bindings = await this.files.resolveBindings(
      sessionId,
      userId,
      requestedBindings,
      session.modelContract,
    );
    const parameterProfilesBySlot = this.parameterProfiles(session.modelContract, session.context);
    await this.pipeStream(
      `${this.baseUrl}/runs/${runId}/data-scan/stream`,
      {
        expected_session_revision: session.stateRevision,
        bindings,
        parameter_profiles_by_slot: parameterProfilesBySlot,
      },
      response,
    );
  }

  async streamAlignment(
    sessionId: string,
    runId: string,
    userId: string,
    autoTransform: boolean,
    response: Response,
  ): Promise<void> {
    const session = await this.requireActiveRun(sessionId, runId, userId);
    await this.pipeStream(
      `${this.baseUrl}/runs/${runId}/alignment/stream`,
      { expected_session_revision: session.stateRevision, auto_transform: Boolean(autoTransform) },
      response,
    );
  }

  async startAlignment(
    sessionId: string,
    runId: string,
    userId: string,
    autoTransform: boolean,
  ): Promise<any> {
    const session = await this.requireActiveRun(sessionId, runId, userId);
    const result = await this.http.axiosRef.post(
      `${this.baseUrl}/runs/${runId}/alignment`,
      {
        expected_session_revision: session.stateRevision,
        auto_transform: Boolean(autoTransform),
      },
      { headers: this.headers },
    );
    return result.data;
  }

  async streamEvents(
    sessionId: string,
    runId: string,
    userId: string,
    afterSeq: number,
    response: Response,
  ): Promise<void> {
    if (!Number.isSafeInteger(afterSeq) || afterSeq < 0) {
      throw new HttpException('afterSeq must be a non-negative integer', HttpStatus.BAD_REQUEST);
    }
    await this.requireRunAccess(sessionId, userId);
    const current = await this.http.axiosRef.get(`${this.baseUrl}/runs/${runId}`, {
      headers: this.headers,
    });
    if (current.data?.run?.session_id !== sessionId || current.data?.run?.user_id !== userId) {
      throw new HttpException('AgentRun not found', HttpStatus.NOT_FOUND);
    }
    await this.pipeEventStream(
      `${this.baseUrl}/runs/${runId}/events/stream`,
      afterSeq,
      response,
      async () => this.persistTranscriptFromEvents(sessionId, runId),
    );
  }

  async getRun(sessionId: string, runId: string, userId: string): Promise<any> {
    await this.requireRunAccess(sessionId, userId);
    const result = await this.http.axiosRef.get(`${this.baseUrl}/runs/${runId}`, { headers: this.headers });
    if (result.data?.run?.session_id !== sessionId || result.data?.run?.user_id !== userId) {
      throw new HttpException('AgentRun not found', HttpStatus.NOT_FOUND);
    }
    return result.data;
  }

  async cancelRun(sessionId: string, runId: string, userId: string): Promise<any> {
    await this.requireActiveRun(sessionId, runId, userId);
    const result = await this.http.axiosRef.post(
      `${this.baseUrl}/runs/${runId}/cancel`,
      {},
      { headers: this.headers },
    );
    return result.data;
  }

  async retryRun(sessionId: string, runId: string, userId: string): Promise<any> {
    const session = await this.chat.requireOwnedSession(sessionId, userId);
    if (session.activeRunId !== runId) {
      throw new HttpException('AgentRun is not active', HttpStatus.CONFLICT);
    }
    const previousResponse = await this.http.axiosRef.get(
      `${this.baseUrl}/runs/${runId}`,
      { headers: this.headers },
    );
    const previous = previousResponse.data?.run;
    if (!previous || previous.session_id !== sessionId || previous.user_id !== userId) {
      throw new HttpException('AgentRun not found', HttpStatus.NOT_FOUND);
    }
    if (previous.status !== 'failed' || previous.error?.retryable !== true) {
      throw new HttpException(
        'Only failed retryable AgentRuns can be retried',
        HttpStatus.CONFLICT,
      );
    }

    const currentRevision = Number(session.stateRevision || 0);
    const created = await this.http.axiosRef.post(
      `${this.baseUrl}/runs`,
      {
        session_id: sessionId,
        user_id: userId,
        retry_from_run_id: runId,
        input_snapshot: {},
        session_snapshot: {
          revision: currentRevision + 1,
          context: session.context || {},
          task_spec: session.taskSpec || {},
          recommended_model: session.recommendedModel || {},
          model_contract: session.modelContract || {},
        },
      },
      { headers: this.headers },
    );
    const run = created.data;
    try {
      await this.chat.activateRetryRun(
        sessionId,
        userId,
        runId,
        run._id,
        currentRevision,
      );
    } catch (error) {
      await this.stopQuietly(run._id, 'stale');
      throw error;
    }
    await this.http.axiosRef.post(
      `${this.baseUrl}/runs/${run._id}/start`,
      {},
      { headers: this.headers },
    );
    return run;
  }

  compatibilityStream(sessionId: string, userId: string, query: string): Observable<{ event?: string; data: any }> {
    return new Observable((observer) => {
      const transcript: RunTranscript = { text: '', tools: [], error: '' };
      this.createAndActivate(sessionId, userId, query)
        .then((run) => this.http.axiosRef({
          url: `${this.baseUrl}/runs/${run._id}/start/stream`,
          method: 'POST',
          headers: { ...this.headers, Accept: 'text/event-stream' },
          responseType: 'stream',
          data: {},
        }))
        .then((upstream) => {
          const decoder = new SseDecoder();
          upstream.data.on('data', (chunk: Buffer) => {
            for (const event of decoder.push(chunk)) {
              const payload = event.data;
              this.captureTranscriptEvent(transcript, payload);
              const legacy = payload?.type === 'token'
                ? { ...payload, message: payload?.data?.text || '' }
                : payload;
              observer.next({ event: event.event, data: legacy });
            }
          });
          upstream.data.on('end', () => {
            void this.persistTranscript(sessionId, transcript).finally(() => observer.complete());
          });
          upstream.data.on('error', (error: Error) => observer.error(error));
        })
        .catch((error) => observer.error(error));
    });
  }

  compatibilityDataScan(
    sessionId: string,
    userId: string,
    slotId: string,
    fileId: string,
  ): Observable<{ event?: string; data: any }> {
    return new Observable((observer) => {
      this.chat.requireOwnedSession(sessionId, userId)
        .then(async (session) => {
          if (!session.activeRunId) throw new HttpException('No active AgentRun', HttpStatus.CONFLICT);
          const slots = Array.isArray(session.modelContract?.Required_slots)
            ? session.modelContract.Required_slots
            : [];
          const matched = slots.find((slot: any) =>
            slot?.Slot_id === slotId || slot?.Input_name === slotId.split('@@@').at(-1),
          );
          if (!matched?.Slot_id) throw new HttpException('Unknown contract slot', HttpStatus.BAD_REQUEST);
          await this.files.resolveBindings(
            sessionId,
            userId,
            [{ slotId: matched.Slot_id, fileId }],
            session.modelContract,
          );
          const bindings = await this.files.resolveCurrentBindings(sessionId, userId, session.modelContract);
          return this.http.axiosRef({
            url: `${this.baseUrl}/runs/${session.activeRunId}/data-scan/stream`,
            method: 'POST',
            headers: { ...this.headers, Accept: 'text/event-stream' },
            responseType: 'stream',
            data: {
              expected_session_revision: session.stateRevision,
              bindings,
              parameter_profiles_by_slot: this.parameterProfiles(session.modelContract, session.context),
            },
          });
        })
        .then((upstream) => {
          const decoder = new SseDecoder();
          upstream.data.on('data', (chunk: Buffer) => {
            for (const event of decoder.push(chunk)) {
              if (event.data?.type === 'final' && event.data?.data?.dataProfilesBySlot) {
                const first = Object.values(event.data.data.dataProfilesBySlot)[0] as any;
                observer.next({ ...event, data: { ...event.data, profile: first?.profile || null } });
              } else {
                observer.next(event);
              }
            }
          });
          upstream.data.on('end', () => observer.complete());
          upstream.data.on('error', (error: Error) => observer.error(error));
        })
        .catch((error) => observer.error(error));
    });
  }

  async compatibilityAlignment(sessionId: string, userId: string): Promise<any> {
    const session = await this.chat.requireOwnedSession(sessionId, userId);
    if (!session.activeRunId) throw new HttpException('No active AgentRun', HttpStatus.CONFLICT);
    const response = await this.http.axiosRef({
      url: `${this.baseUrl}/runs/${session.activeRunId}/alignment/stream`,
      method: 'POST',
      headers: { ...this.headers, Accept: 'text/event-stream' },
      responseType: 'stream',
      data: { expected_session_revision: session.stateRevision, auto_transform: false },
    });
    return new Promise((resolve, reject) => {
      const decoder = new SseDecoder();
      let final: any;
      response.data.on('data', (chunk: Buffer) => {
        for (const event of decoder.push(chunk)) {
          if (event.data?.type === 'final') final = event.data?.data;
          if (event.data?.type === 'error') reject(new Error(event.data?.data?.message || 'Alignment failed'));
        }
      });
      response.data.on('end', () => {
        void (async () => {
          if (!final) throw new Error('Alignment stream ended without final');
          const latest = await this.chat.requireOwnedSession(sessionId, userId);
          resolve({
            status: final.status,
            session_id: sessionId,
            alignment_result: latest.alignmentResult || final.alignmentResult,
            alignment_status: latest.alignmentStatus,
          });
        })().catch(reject);
      });
      response.data.on('error', reject);
    });
  }

  private async requireRunAccess(sessionId: string, userId: string) {
    return this.chat.requireOwnedSession(sessionId, userId);
  }

  private parameterProfiles(modelContract: any, context: any): Record<string, any> {
    const values = context && typeof context === 'object' ? context : {};
    const slots = Array.isArray(modelContract?.Required_slots) ? modelContract.Required_slots : [];
    return Object.fromEntries(slots
      .filter((slot: any) => {
        const type = String(slot?.Data_type || '').toLowerCase();
        return ['parameter', 'int', 'integer', 'float', 'double', 'number', 'string', 'text', 'boolean', 'bool', 'scalar']
          .some((marker) => type.includes(marker));
      })
      .filter((slot: any) => slot?.Slot_id && values[slot.Input_name] !== undefined && values[slot.Input_name] !== null)
      .map((slot: any) => [slot.Slot_id, {
        slotId: slot.Slot_id,
        fileId: `parameter:${slot.Slot_id}`,
        inputHash: `sha256:${createHash('sha256').update(JSON.stringify(values[slot.Input_name])).digest('hex')}`,
        inputBindingRevision: 1,
        profile: {
          Form: 'Parameter',
          Parameter: { name: slot.Input_name, value: values[slot.Input_name] },
          Semantic: { Abstract: slot.Semantic_requirement || slot.Input_name },
        },
      }]));
  }

  private async requireActiveRun(sessionId: string, runId: string, userId: string) {
    const session = await this.chat.requireOwnedSession(sessionId, userId);
    if (session.activeRunId !== runId) {
      throw new HttpException('AgentRun is not active', HttpStatus.CONFLICT);
    }
    return session;
  }

  // 向客户端流式传输数据
  private async pipeStream(
    url: string,
    data: any,
    response: Response,
    onEvent?: (event: any) => void,
    beforeEnd?: () => Promise<void>,
  ): Promise<void> {
    const upstream = await this.http.axiosRef({
      url,
      method: 'POST',
      headers: { ...this.headers, Accept: 'text/event-stream' },
      responseType: 'stream',
      data,
    });
    await this.pipeReadableStream(upstream.data, response, onEvent, beforeEnd);
  }

  private async pipeEventStream(
    url: string,
    afterSeq: number,
    response: Response,
    beforeEnd?: () => Promise<void>,
  ): Promise<void> {
    const upstream = await this.http.axiosRef({
      url,
      method: 'GET',
      headers: { ...this.headers, Accept: 'text/event-stream' },
      responseType: 'stream',
      params: { after_seq: afterSeq },
    });
    await this.pipeReadableStream(upstream.data, response, undefined, beforeEnd);
  }

  private async pipeReadableStream(
    stream: NodeJS.ReadableStream & { destroy?: () => void },
    response: Response,
    onEvent?: (event: any) => void,
    beforeEnd?: () => Promise<void>,
  ): Promise<void> {
    response.status(HttpStatus.OK);
    response.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    response.setHeader('Cache-Control', 'no-cache, no-transform');
    response.setHeader('Connection', 'keep-alive');
    response.setHeader('X-Accel-Buffering', 'no');
    response.flushHeaders();
    await new Promise<void>((resolve, reject) => {
      const decoder = new SseDecoder();
      let settled = false;
      const finish = (error?: Error) => {
        if (settled) return;
        settled = true;
        response.off('close', onClientClose);
        if (error) reject(error);
        else resolve();
      };
      const onClientClose = () => {
        if (response.writableEnded) return;
        stream.destroy?.();
        finish();
      };
      response.once('close', onClientClose);
      stream.on('error', (error: Error) => {
        if (response.destroyed) finish();
        else finish(error);
      });
      stream.on('data', (chunk: Buffer) => {
        for (const event of decoder.push(chunk)) onEvent?.(event.data);
        if (!response.destroyed && !response.writableEnded) response.write(chunk);
      });
      stream.on('end', () => {
        void (async () => {
          await beforeEnd?.();
          if (!response.destroyed && !response.writableEnded) response.end();
          finish();
        })().catch((error: Error) => finish(error));
      });
    });
  }

  private captureTranscriptEvent(transcript: RunTranscript, event: any): void {
    if (event?.type === 'token') {
      transcript.text += String(event?.data?.text || '');
      return;
    }
    if (event?.type === 'error') {
      transcript.error = String(event?.data?.message || 'Agent 执行失败');
      return;
    }
    if (event?.type === 'tool_call') {
      const kind = String(event?.data?.name || event?.data?.tool || '').trim();
      if (!kind) return;
      const id = String(event?.data?.id || `${kind}:${transcript.tools.length + 1}`);
      const titles = TOOL_TITLES[kind];
      transcript.tools.push({
        id,
        kind,
        status: 'running',
        title: titles?.running || `正在执行 ${kind}...`,
      });
      return;
    }
    if (event?.type !== 'tool_result') return;
    const kind = String(event?.data?.tool || event?.data?.name || '').trim();
    if (!kind) return;
    const result = event?.data?.result;
    const failed = result?.status === 'error';
    const existing = [...transcript.tools]
      .reverse()
      .find((tool) => tool.kind === kind && tool.status === 'running');
    const titles = TOOL_TITLES[kind];
    const completed: StoredToolEvent = {
      id: existing?.id || `${kind}:${transcript.tools.length + 1}`,
      kind,
      status: failed ? 'error' : 'success',
      title: failed ? `${titles?.done || kind}失败` : titles?.done || `${kind}执行完成`,
      result,
    };
    if (existing) Object.assign(existing, completed);
    else transcript.tools.push(completed);
  }

  private async persistTranscriptFromEvents(sessionId: string, runId: string): Promise<void> {
    const transcript: RunTranscript = { text: '', tools: [], error: '' };
    let cursor = 0;
    while (true) {
      const result = await this.http.axiosRef.get(`${this.baseUrl}/runs/${runId}/events`, {
        headers: this.headers,
        params: { after_seq: cursor, limit: 10_000 },
      });
      const events = Array.isArray(result.data?.events) ? result.data.events : [];
      for (const event of events) {
        this.captureTranscriptEvent(transcript, event);
        cursor = Math.max(cursor, Number(event?.seq) || 0);
      }
      if (events.length < 10_000) break;
    }
    await this.persistTranscript(sessionId, transcript, runId);
  }

  private async persistTranscript(
    sessionId: string,
    transcript: RunTranscript,
    runId?: string,
  ): Promise<void> {
    const content = transcript.text.trim() || transcript.error;
    if (!content && transcript.tools.length === 0) return;
    try {
      if (runId) {
        await this.chat.saveAgentRunMessage(sessionId, runId, content, transcript.tools);
      } else {
        await this.chat.saveMessage(sessionId, 'AI', content, transcript.tools);
      }
    } catch {
      // The stream response has already been delivered; history persistence is best effort.
    }
  }

  private async stopQuietly(runId: string, action: 'stale' | 'cancel'): Promise<void> {
    try {
      await this.http.axiosRef.post(`${this.baseUrl}/runs/${runId}/${action}`, {}, { headers: this.headers });
    } catch {
      // Best-effort cleanup after the Session CAS has already decided ownership.
    }
  }
}
