import { Body, Controller, Headers, HttpException, HttpStatus, Param, Post } from '@nestjs/common';
import { ArtifactType, ChatService } from './chat.service';

@Controller('api/internal/agent')
export class InternalAgentController {
  constructor(private readonly chat: ChatService) {}

  @Post('sessions/:sessionId/publish')
  async publish(
    @Param('sessionId') sessionId: string,
    @Headers('x-agent-token') token: string | undefined,
    @Body() body: {
      runId: string;
      userId: string;
      expectedSessionRevision: number;
      artifactType: ArtifactType;
      payload: any;
    },
  ) {
    if (!process.env.AGENT_INTERNAL_TOKEN || token !== process.env.AGENT_INTERNAL_TOKEN) {
      throw new HttpException('Unauthorized agent request', HttpStatus.UNAUTHORIZED);
    }
    if (
      !body?.runId || !body?.userId || !Number.isInteger(body?.expectedSessionRevision) ||
      !['task_spec', 'recommended_model', 'model_contract', 'data_profiles', 'alignment_result'].includes(body?.artifactType)
    ) {
      throw new HttpException('Invalid publish request', HttpStatus.BAD_REQUEST);
    }
    const session = await this.chat.publishArtifact(sessionId, body);
    return { stateRevision: session.stateRevision, workflowStage: session.workflowStage };
  }
}
