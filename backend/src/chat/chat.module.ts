import { Module } from '@nestjs/common';
import { MongooseModule } from '@nestjs/mongoose';
import { HttpModule } from '@nestjs/axios';
import { ChatController } from './chat.controller';
import { ChatService } from './chat.service';
import { Session, SessionSchema } from './schemas/session.schema';
import { Message, MessageSchema } from './schemas/message.schema';
import { AuthModule } from '../auth/auth.module';
import { DataModule } from '../data/data.module';
import { AgentRunController } from './agent-run.controller';
import { InternalAgentController } from './internal-agent.controller';
import { AgentRunService } from './agent-run.service';
import { LegacyAgentController } from './legacy-agent.controller';

@Module({
  imports: [
    HttpModule,
    AuthModule,
    DataModule,
    MongooseModule.forFeature([
      { name: Session.name, schema: SessionSchema },
      { name: Message.name, schema: MessageSchema },
    ]),
  ],
  controllers: [ChatController, AgentRunController, InternalAgentController, LegacyAgentController],
  providers: [ChatService, AgentRunService],
})
export class ChatModule {}
