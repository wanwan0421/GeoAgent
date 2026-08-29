import { HttpException } from '@nestjs/common';
import { ChatService } from './chat.service';

describe('ChatService Session ownership', () => {
  const makeService = () => {
    const sessionModel = {
      findOneAndUpdate: jest.fn(),
      findOne: jest.fn(),
    };
    return {
      service: new ChatService(sessionModel as any, {} as any),
      sessionModel,
    };
  };

  it('whitelists ordinary Session updates', async () => {
    const { service, sessionModel } = makeService();
    sessionModel.findOneAndUpdate.mockReturnValue({ exec: jest.fn().mockResolvedValue({}) });
    await service.updateSession('507f1f77bcf86cd799439011', {
      title: 'new title',
      activeRunId: 'forbidden',
      stateRevision: 999,
      taskSpec: { injected: true },
    } as any, 'user-1');

    const update = sessionModel.findOneAndUpdate.mock.calls[0][1];
    expect(update.$set.title).toBe('new title');
    expect(update.$set.activeRunId).toBeUndefined();
    expect(update.$set.stateRevision).toBeUndefined();
    expect(update.$set.taskSpec).toBeUndefined();
  });

  it('publishes only with user, activeRunId and expected revision CAS', async () => {
    const { service, sessionModel } = makeService();
    sessionModel.findOneAndUpdate.mockReturnValue({
      exec: jest.fn().mockResolvedValue({ stateRevision: 4, activeRunId: 'run-1' }),
    });
    await service.publishArtifact('507f1f77bcf86cd799439011', {
      runId: 'run-1',
      userId: 'user-1',
      expectedSessionRevision: 3,
      artifactType: 'task_spec',
      payload: { Domain: 'hydrology' },
    });
    const filter = sessionModel.findOneAndUpdate.mock.calls[0][0];
    expect(filter).toMatchObject({ userId: 'user-1', activeRunId: 'run-1', stateRevision: 3 });
  });

  it('returns an idempotent prior publication but rejects a conflicting one', async () => {
    const { service, sessionModel } = makeService();
    sessionModel.findOneAndUpdate.mockReturnValue({ exec: jest.fn().mockResolvedValue(null) });
    sessionModel.findOne.mockReturnValue({
      exec: jest.fn().mockResolvedValue({
        activeRunId: 'run-1',
        artifactPublications: { task_spec: { runId: 'run-1', sourceRevision: 3 } },
      }),
    });
    await expect(service.publishArtifact('507f1f77bcf86cd799439011', {
      runId: 'run-1', userId: 'user-1', expectedSessionRevision: 3,
      artifactType: 'task_spec', payload: { Domain: 'hydrology' },
    })).resolves.toBeTruthy();

    sessionModel.findOne.mockReturnValue({ exec: jest.fn().mockResolvedValue(null) });
    await expect(service.publishArtifact('507f1f77bcf86cd799439011', {
      runId: 'run-1', userId: 'user-1', expectedSessionRevision: 3,
      artifactType: 'task_spec', payload: { Domain: 'hydrology' },
    })).rejects.toBeInstanceOf(HttpException);
  });

  it('records lastSuccessfulRunId only for a succeeded alignment', async () => {
    const { service, sessionModel } = makeService();
    sessionModel.findOneAndUpdate.mockReturnValue({
      exec: jest.fn().mockResolvedValue({ stateRevision: 5 }),
    });
    await service.publishArtifact('507f1f77bcf86cd799439011', {
      runId: 'run-1', userId: 'user-1', expectedSessionRevision: 4,
      artifactType: 'alignment_result',
      payload: {
        status: 'partial',
        runStatus: 'degraded',
        result: { overall_score: 0.6, go_no_go: 'conditional', can_run_now: false },
      },
    });
    const degradedUpdate = sessionModel.findOneAndUpdate.mock.calls[0][1].$set;
    expect(degradedUpdate.lastSuccessfulRunId).toBeUndefined();

    await service.publishArtifact('507f1f77bcf86cd799439011', {
      runId: 'run-2', userId: 'user-1', expectedSessionRevision: 5,
      artifactType: 'alignment_result',
      payload: {
        status: 'matched',
        runStatus: 'succeeded',
        result: { overall_score: 1, go_no_go: 'go', can_run_now: true },
      },
    });
    const succeededUpdate = sessionModel.findOneAndUpdate.mock.calls[1][1].$set;
    expect(succeededUpdate.lastSuccessfulRunId).toBe('run-2');
  });
});
