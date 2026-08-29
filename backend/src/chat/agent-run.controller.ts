import { Body, Controller, Get, Param, Post, Query, Req, Res } from '@nestjs/common';
import type { Request, Response } from 'express';
import { AuthService } from '../auth/auth.service';
import { resolveRequestUserId } from '../auth/request-user';
import { AgentRunService } from './agent-run.service';

@Controller('api/chat/sessions/:sessionId/runs')
export class AgentRunController {
  constructor(
    private readonly runs: AgentRunService,
    private readonly auth: AuthService,
  ) {}

  @Post()
  async create(
    @Param('sessionId') sessionId: string,
    @Body('query') query: string,
    @Req() req: Request,
  ) {
    const run = await this.runs.createAndStart(
      sessionId,
      await resolveRequestUserId(req, this.auth),
      query,
    );
    return { run };
  }

  @Post('stream')
  async start(
    @Param('sessionId') sessionId: string,
    @Body('query') query: string,
    @Req() req: Request,
    @Res() res: Response,
  ) {
    await this.runs.streamNewRun(sessionId, await resolveRequestUserId(req, this.auth), query, res);
  }

  @Post(':runId/data-scan')
  async startScan(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Body('bindings') bindings: Array<{ slotId: string; fileId: string }>,
    @Req() req: Request,
  ) {
    return this.runs.startDataScan(
      sessionId,
      runId,
      await resolveRequestUserId(req, this.auth),
      bindings,
    );
  }

  @Post(':runId/data-scan/stream')
  async scan(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Body('bindings') bindings: Array<{ slotId: string; fileId: string }>,
    @Req() req: Request,
    @Res() res: Response,
  ) {
    await this.runs.streamDataScan(
      sessionId,
      runId,
      await resolveRequestUserId(req, this.auth),
      bindings,
      res,
    );
  }

  @Post(':runId/alignment')
  async startAlign(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Body('autoTransform') autoTransform: boolean,
    @Req() req: Request,
  ) {
    return this.runs.startAlignment(
      sessionId,
      runId,
      await resolveRequestUserId(req, this.auth),
      autoTransform,
    );
  }

  @Post(':runId/alignment/stream')
  async align(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Body('autoTransform') autoTransform: boolean,
    @Req() req: Request,
    @Res() res: Response,
  ) {
    await this.runs.streamAlignment(
      sessionId,
      runId,
      await resolveRequestUserId(req, this.auth),
      autoTransform,
      res,
    );
  }

  @Get(':runId/events/stream')
  async events(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Query('afterSeq') afterSeq: string | undefined,
    @Req() req: Request,
    @Res() res: Response,
  ) {
    await this.runs.streamEvents(
      sessionId,
      runId,
      await resolveRequestUserId(req, this.auth),
      Number(afterSeq || 0),
      res,
    );
  }

  @Post(':runId/cancel')
  async cancel(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Req() req: Request,
  ) {
    return this.runs.cancelRun(sessionId, runId, await resolveRequestUserId(req, this.auth));
  }

  @Post(':runId/retry')
  async retry(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Req() req: Request,
  ) {
    const run = await this.runs.retryRun(
      sessionId,
      runId,
      await resolveRequestUserId(req, this.auth),
    );
    return { run };
  }

  @Get(':runId')
  async get(
    @Param('sessionId') sessionId: string,
    @Param('runId') runId: string,
    @Req() req: Request,
  ) {
    return this.runs.getRun(sessionId, runId, await resolveRequestUserId(req, this.auth));
  }
}
