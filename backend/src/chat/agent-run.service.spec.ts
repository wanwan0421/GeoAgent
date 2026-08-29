import { AgentRunService } from './agent-run.service';

describe('AgentRunService history persistence', () => {
  const previousAgentUrl = process.env.agentUrl;
  const previousToken = process.env.AGENT_INTERNAL_TOKEN;

  beforeEach(() => {
    process.env.agentUrl = 'http://agent.test/api/agent';
    process.env.AGENT_INTERNAL_TOKEN = 'internal-token';
  });

  afterAll(() => {
    process.env.agentUrl = previousAgentUrl;
    process.env.AGENT_INTERNAL_TOKEN = previousToken;
  });

  it('stores the user turn and the streamed AI text with tool results', async () => {
    const http = {
      axiosRef: {
        post: jest.fn().mockResolvedValue({ data: { _id: 'run-1' } }),
      },
    };
    const chat = {
      requireOwnedSession: jest.fn().mockResolvedValue({ stateRevision: 0 }),
      activateRun: jest.fn().mockResolvedValue({ stateRevision: 1 }),
      saveMessage: jest.fn().mockResolvedValue({}),
    };
    const service = new AgentRunService(http as any, chat as any, {} as any);
    jest.spyOn(service as any, 'pipeStream').mockImplementation(
      async (_url: string, _data: any, _response: any, onEvent: (event: any) => void) => {
        onEvent({ type: 'tool_call', data: { id: 'call-1', name: 'search_relevant_models' } });
        onEvent({
          type: 'tool_result',
          data: { tool: 'search_relevant_models', result: { status: 'success', models: [{ modelMd5: 'm1' }] } },
        });
        onEvent({ type: 'token', data: { text: '推荐理由' } });
      },
    );

    await service.streamNewRun('507f1f77bcf86cd799439011', 'user-1', '推荐模型', {} as any);

    expect(chat.saveMessage).toHaveBeenNthCalledWith(
      1,
      '507f1f77bcf86cd799439011',
      'user',
      '推荐模型',
    );
    expect(chat.saveMessage).toHaveBeenNthCalledWith(
      2,
      '507f1f77bcf86cd799439011',
      'AI',
      '推荐理由',
      [expect.objectContaining({
        id: 'call-1',
        kind: 'search_relevant_models',
        status: 'success',
        result: expect.objectContaining({ status: 'success' }),
      })],
    );
  });

  it('creates a new run for an explicitly retryable failure without adding a user turn', async () => {
    const post = jest
      .fn()
      .mockResolvedValueOnce({ data: { _id: 'run-2', retry_of_run_id: 'run-1' } })
      .mockResolvedValueOnce({ data: { accepted: true } });
    const http = {
      axiosRef: {
        get: jest.fn().mockResolvedValue({
          data: {
            run: {
              _id: 'run-1',
              session_id: 'session-1',
              user_id: 'user-1',
              status: 'failed',
              error: { retryable: true },
            },
          },
        }),
        post,
      },
    };
    const chat = {
      requireOwnedSession: jest.fn().mockResolvedValue({
        activeRunId: 'run-1',
        stateRevision: 7,
        taskSpec: { Domain: 'hydrology' },
      }),
      activateRetryRun: jest.fn().mockResolvedValue({ stateRevision: 8 }),
      saveMessage: jest.fn(),
    };
    const service = new AgentRunService(http as any, chat as any, {} as any);

    const run = await service.retryRun('session-1', 'run-1', 'user-1');

    expect(run).toEqual({ _id: 'run-2', retry_of_run_id: 'run-1' });
    expect(post).toHaveBeenNthCalledWith(
      1,
      'http://agent.test/api/agent/runs',
      expect.objectContaining({ retry_from_run_id: 'run-1', input_snapshot: {} }),
      expect.any(Object),
    );
    expect(chat.activateRetryRun).toHaveBeenCalledWith(
      'session-1',
      'user-1',
      'run-1',
      'run-2',
      7,
    );
    expect(chat.saveMessage).not.toHaveBeenCalled();
  });
});
