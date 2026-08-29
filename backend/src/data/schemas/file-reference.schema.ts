import { Prop, Schema, SchemaFactory } from '@nestjs/mongoose';
import { HydratedDocument } from 'mongoose';

export type FileReferenceDocument = HydratedDocument<FileReference>;

@Schema({ timestamps: true, collection: 'agentFileReferences' })
export class FileReference {
  @Prop({ required: true, unique: true, index: true })
  fileId: string;

  @Prop({ required: true, index: true })
  userId: string;

  @Prop({ required: true, index: true })
  sessionId: string;

  @Prop({ required: true })
  originalName: string;

  @Prop({ required: true })
  internalPath: string;

  @Prop({ required: true })
  sha256: string;

  @Prop({ required: true })
  size: number;

  @Prop()
  mimeType?: string;

  @Prop({ default: 'active' })
  status: 'active' | 'deleted';
}

export const FileReferenceSchema = SchemaFactory.createForClass(FileReference);
FileReferenceSchema.index({ sessionId: 1, userId: 1, createdAt: -1 });

export type FileBindingDocument = HydratedDocument<FileBinding>;

@Schema({ timestamps: true, collection: 'agentFileBindings' })
export class FileBinding {
  @Prop({ required: true })
  sessionId: string;

  @Prop({ required: true })
  slotId: string;

  @Prop({ required: true })
  fileId: string;

  @Prop({ required: true })
  inputHash: string;

  @Prop({ default: 0, min: 0 })
  revision: number;
}

export const FileBindingSchema = SchemaFactory.createForClass(FileBinding);
FileBindingSchema.index({ sessionId: 1, slotId: 1 }, { unique: true });
