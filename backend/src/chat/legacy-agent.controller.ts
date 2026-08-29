import { Controller, HttpException, HttpStatus, Param, Query, Req, Sse } from '@nestjs/common';
import type { Request } from 'express';
import { defer, from, mergeMap } from 'rxjs';
import { AuthService } from '../auth/auth.service';
import { resolveRequestUserId } from '../auth/request-user';
import { AgentRunService } from './agent-run.service';

/** One-release compatibility adapter; it owns no state or persistence. */
@Controller('api/data-mapping')
export class LegacyAgentController {
  constructor(private readonly runs: AgentRunService, private readonly auth: AuthService) {}

  @Sse('sessions/:sessionId/data-scan')
  scan(
    @Param('sessionId') sessionId: string,
    @Query('slotId') slotId: string,
    @Query('slotKey') slotKey: string,
    @Query('fileId') fileId: string,
    @Req() req: Request,
  ) {
    const resolvedSlot = slotId || slotKey;
    if (!resolvedSlot || !fileId) {
      throw new HttpException('slotId and fileId are required', HttpStatus.BAD_REQUEST);
    }
    return defer(() => from(resolveRequestUserId(req, this.auth)).pipe(
      mergeMap((userId) => this.runs.compatibilityDataScan(sessionId, userId, resolvedSlot, fileId)),
    ));
  }
}
