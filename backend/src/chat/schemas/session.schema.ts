import { Prop, Schema, SchemaFactory } from '@nestjs/mongoose';
import { HydratedDocument } from 'mongoose';

export type SessionDocument = HydratedDocument<Session>;

@Schema({ timestamps: true })
export class Session {
    @Prop({ required: true })
    title: string;

    @Prop()
    userId?: string;

    @Prop({ default: 0 })
    messageCount: number;

    @Prop({ default: 0, min: 0 })
    stateRevision: number;

    @Prop({ default: 2 })
    schemaVersion: number;

    @Prop()
    activeRunId?: string;

    @Prop()
    lastSuccessfulRunId?: string;

    @Prop()
    workflowStage?: string;

    @Prop()
    lastMessage?: string;

    @Prop({ default: Date.now })
    createdAt: Date;

    @Prop({ default: Date.now })
    updatedAt: Date;

    @Prop({ type: Object })
    recommendedModel?: {
        name: string;
        md5: string;
        description: string;
        workflow: any[];
    };

    @Prop({ type: Object })
    profile?: any;

    @Prop({ type: Object, default: {} })
    dataProfilesBySlot?: Record<string, any>;

    @Prop({ type: Object })
    taskSpec?: any;

    @Prop({ type: Object })
    modelContract?: any;

    @Prop({ type: Object })
    alignmentResult?: any;

    @Prop()
    alignmentStatus?: string;

    @Prop()
    goNoGo?: string;

    @Prop()
    canRunNow?: boolean;

    @Prop({ type: Object })
    context?: any;

    @Prop({ type: Object, default: {} })
    artifactPublications?: Record<string, {
        runId: string;
        sourceRevision: number;
    }>;
}

export const SessionSchema = SchemaFactory.createForClass(Session);
