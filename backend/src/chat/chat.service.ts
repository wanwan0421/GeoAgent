import { HttpException, HttpStatus, Injectable } from '@nestjs/common';
import { InjectModel } from '@nestjs/mongoose';
import { Model, Types } from 'mongoose';
import { Message, MessageDocument } from './schemas/message.schema';
import { Session, SessionDocument } from './schemas/session.schema';

export type ArtifactType =
  | 'task_spec'
  | 'recommended_model'
  | 'model_contract'
  | 'data_profiles'
  | 'alignment_result';

export type PublishArtifactRequest = {
  runId: string;
  userId: string;
  expectedSessionRevision: number;
  artifactType: ArtifactType;
  payload: any;
};

@Injectable()
export class ChatService {
  constructor(
    @InjectModel(Session.name) private readonly sessionModel: Model<SessionDocument>,
    @InjectModel(Message.name) private readonly messageModel: Model<MessageDocument>,
  ) {}

  async requireOwnedSession(sessionId: string, userId: string): Promise<SessionDocument> {
    if (!Types.ObjectId.isValid(sessionId)) {
      throw new HttpException('Session not found', HttpStatus.NOT_FOUND);
    }
    const session = await this.sessionModel.findOne({ _id: sessionId, userId }).exec();
    if (!session) {
      throw new HttpException('Session not found', HttpStatus.NOT_FOUND);
    }
    return session;
  }

  async createSession(title: string | undefined, userId: string): Promise<Session> {
    return new this.sessionModel({
      title: title || '新对话',
      userId,
      messageCount: 0,
      stateRevision: 0,
      schemaVersion: 2,
      dataProfilesBySlot: {},
      artifactPublications: {},
    }).save();
  }

  async getSessions(userId: string, limit = 50): Promise<Session[]> {
    return this.sessionModel.find({ userId }).sort({ updatedAt: -1 }).limit(limit).exec();
  }

  async getSession(sessionId: string, userId: string): Promise<Session | null> {
    return this.sessionModel.findOne({ _id: sessionId, userId }).exec();
  }

  async updateSession(sessionId: string, updates: Partial<Session>, userId: string): Promise<Session | null> {
    const allowed: Partial<Session> = {};
    if (typeof updates.title === 'string') {
      allowed.title = updates.title.trim().slice(0, 200);
    }
    if (updates.context && typeof updates.context === 'object') {
      allowed.context = updates.context;
    }
    return this.sessionModel.findOneAndUpdate(
      { _id: sessionId, userId },
      { $set: { ...allowed, updatedAt: new Date() } },
      { new: true },
    ).exec();
  }

  // 激活一个新的Agent执行任务，将其与指定的会话关联，并重置相关的工作流状态和产物信息。
  async activateRun(
    sessionId: string,
    userId: string,
    runId: string,
    expectedRevision: number,
  ): Promise<SessionDocument> {
    const revisionFilter = expectedRevision === 0 ? { $in: [0, null] } : expectedRevision;
    const session = await this.sessionModel.findOneAndUpdate(
      { _id: sessionId, userId, stateRevision: revisionFilter, schemaVersion: 2 },
      {
        $set: {
          activeRunId: runId,
          workflowStage: 'pending',
          artifactPublications: {},
          taskSpec: null,
          recommendedModel: null,
          modelContract: null,
          dataProfilesBySlot: {},
          alignmentResult: null,
          alignmentStatus: null,
          goNoGo: null,
          canRunNow: null,
          updatedAt: new Date(),
        },
        $inc: { stateRevision: 1 },
      },
      { new: true },
    ).exec();
    if (!session) {
      throw new HttpException('Session revision conflict', HttpStatus.CONFLICT);
    }
    return session;
  }

  async activateRetryRun(
    sessionId: string,
    userId: string,
    previousRunId: string,
    runId: string,
    expectedRevision: number,
  ): Promise<SessionDocument> {
    const revisionFilter = expectedRevision === 0 ? { $in: [0, null] } : expectedRevision;
    const session = await this.sessionModel.findOneAndUpdate(
      {
        _id: sessionId,
        userId,
        activeRunId: previousRunId,
        stateRevision: revisionFilter,
        schemaVersion: 2,
      },
      {
        $set: {
          activeRunId: runId,
          workflowStage: 'pending',
          updatedAt: new Date(),
        },
        $inc: { stateRevision: 1 },
      },
      { new: true },
    ).exec();
    if (!session) {
      throw new HttpException('Session revision or active Run conflict', HttpStatus.CONFLICT);
    }
    return session;
  }

  async publishArtifact(sessionId: string, request: PublishArtifactRequest): Promise<SessionDocument> {
    const update = this.artifactUpdate(request.artifactType, request.payload, request.runId);
    const publicationPath = `artifactPublications.${request.artifactType}`;
    const session = await this.sessionModel.findOneAndUpdate(
      {
        _id: sessionId,
        userId: request.userId,
        activeRunId: request.runId,
        stateRevision: request.expectedSessionRevision,
        schemaVersion: 2,
      },
      {
        $set: {
          ...update,
          [publicationPath]: {
            runId: request.runId,
            sourceRevision: request.expectedSessionRevision,
          },
          updatedAt: new Date(),
        },
        $inc: { stateRevision: 1 },
      },
      { new: true },
    ).exec();
    if (session) {
      return session;
    }

    const existing = await this.sessionModel.findOne({
      _id: sessionId,
      userId: request.userId,
      activeRunId: request.runId,
    }).exec();
    const publication = existing?.artifactPublications?.[request.artifactType];
    if (
      existing &&
      publication?.runId === request.runId &&
      publication?.sourceRevision === request.expectedSessionRevision
    ) {
      return existing;
    }
    throw new HttpException('Session revision or active Run conflict', HttpStatus.CONFLICT);
  }

  private artifactUpdate(type: ArtifactType, payload: any, runId: string): Record<string, any> {
    switch (type) {
      case 'task_spec':
        this.assertObject(payload, type);
        return { taskSpec: payload, workflowStage: 'task-spec' };
      case 'recommended_model':
        this.assertObject(payload, type);
        return {
          recommendedModel: {
            name: payload.name,
            md5: payload.md5,
            description: payload.description,
            workflow: Array.isArray(payload.workflow) ? payload.workflow : [],
          },
          workflowStage: 'model-recommend',
        };
      case 'model_contract':
        if (!Array.isArray(payload?.Required_slots)) {
          throw new HttpException('Invalid model_contract payload', HttpStatus.BAD_REQUEST);
        }
        return { modelContract: payload, workflowStage: 'waiting-for-data' };
      case 'data_profiles':
        this.assertObject(payload, type);
        return {
          dataProfilesBySlot: payload,
          alignmentResult: null,
          alignmentStatus: null,
          goNoGo: null,
          canRunNow: null,
          workflowStage: 'waiting-for-alignment',
        };
      case 'alignment_result': {
        this.assertObject(payload?.result, type);
        const result = payload.result;
        return {
          alignmentResult: result,
          alignmentStatus: payload.status,
          goNoGo: result.go_no_go,
          canRunNow: result.can_run_now,
          workflowStage: 'completed',
          ...(payload.runStatus === 'succeeded' ? { lastSuccessfulRunId: runId } : {}),
        };
      }
      default:
        throw new HttpException('Unsupported artifact type', HttpStatus.BAD_REQUEST);
    }
  }

  private assertObject(value: any, type: string): void {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      throw new HttpException(`Invalid ${type} payload`, HttpStatus.BAD_REQUEST);
    }
  }

  async deleteSession(sessionId: string, userId: string): Promise<void> {
    await this.requireOwnedSession(sessionId, userId);
    await this.messageModel.deleteMany({ sessionId: new Types.ObjectId(sessionId) }).exec();
    await this.sessionModel.findOneAndDelete({ _id: sessionId, userId }).exec();
  }

  async saveMessage(
    sessionId: string,
    role: 'user' | 'AI',
    content: string,
    tools?: any,
  ): Promise<Message> {
    const normalizedTools = Array.isArray(tools) ? tools : tools ? [tools] : [];
    const saved = await new this.messageModel({
      sessionId: new Types.ObjectId(sessionId),
      role,
      content,
      type: normalizedTools.length ? 'tool' : 'text',
      tools: normalizedTools,
    }).save();
    await this.sessionModel.findByIdAndUpdate(sessionId, {
      $inc: { messageCount: 1 },
      $set: { lastMessage: content.slice(0, 100), updatedAt: new Date() },
    }).exec();
    return saved;
  }

  async saveAgentRunMessage(
    sessionId: string,
    runId: string,
    content: string,
    tools?: any,
  ): Promise<Message> {
    const normalizedTools = Array.isArray(tools) ? tools : tools ? [tools] : [];
    const filter = {
      sessionId: new Types.ObjectId(sessionId),
      runId,
    };
    const write = await this.messageModel.updateOne(
      filter,
      {
        $set: {
          role: 'AI',
          content,
          type: normalizedTools.length ? 'tool' : 'text',
          tools: normalizedTools,
          timestamp: new Date(),
        },
        $setOnInsert: filter,
      },
      { upsert: true },
    ).exec();
    const saved = await this.messageModel.findOne(filter).exec();
    if (!saved) {
      throw new HttpException('Failed to persist AgentRun transcript', HttpStatus.INTERNAL_SERVER_ERROR);
    }
    await this.sessionModel.findByIdAndUpdate(sessionId, {
      ...(write.upsertedCount > 0 ? { $inc: { messageCount: 1 } } : {}),
      $set: { lastMessage: content.slice(0, 100), updatedAt: new Date() },
    }).exec();
    return saved;
  }

  async getMessages(sessionId: string, userId: string, limit = 100): Promise<Message[]> {
    await this.requireOwnedSession(sessionId, userId);
    const boundedLimit = Math.min(Math.max(Number(limit) || 100, 1), 500);
    const messages = await this.messageModel
      .find({ sessionId: new Types.ObjectId(sessionId) })
      .sort({ timestamp: -1 })
      .limit(boundedLimit)
      .exec();
    return messages.reverse();
  }

  async clearMessages(sessionId: string, userId: string): Promise<void> {
    await this.requireOwnedSession(sessionId, userId);
    await this.messageModel.deleteMany({ sessionId: new Types.ObjectId(sessionId) }).exec();
    await this.sessionModel.findByIdAndUpdate(sessionId, {
      $set: { messageCount: 0, lastMessage: null, updatedAt: new Date() },
    }).exec();
  }
}
