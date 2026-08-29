import { createHash, randomUUID } from 'crypto';
import { createReadStream } from 'fs';
import { BadRequestException, Injectable, NotFoundException } from '@nestjs/common';
import { InjectModel } from '@nestjs/mongoose';
import { Model } from 'mongoose';
import { Express as ExpressMulter } from 'multer';
import { Session, SessionDocument } from '../chat/schemas/session.schema';
import {
  FileBinding,
  FileBindingDocument,
  FileReference,
  FileReferenceDocument,
} from './schemas/file-reference.schema';

export type TrustedSlotBinding = {
  slot_id: string;
  file_id: string;
  file_path: string;
  input_hash: string;
  input_binding_revision: number;
  required: boolean;
};

@Injectable()
export class FileReferenceService {
  constructor(
    @InjectModel(FileReference.name) private readonly files: Model<FileReferenceDocument>,
    @InjectModel(FileBinding.name) private readonly bindings: Model<FileBindingDocument>,
    @InjectModel(Session.name) private readonly sessions: Model<SessionDocument>,
  ) {}

  async register(
    file: ExpressMulter.File,
    absolutePath: string,
    sessionId: string,
    userId: string,
  ): Promise<FileReferenceDocument> {
    const owned = await this.sessions.exists({ _id: sessionId, userId });
    if (!owned) throw new NotFoundException('Session not found');
    const sha256 = await this.hashFile(absolutePath);
    return this.files.create({
      fileId: randomUUID(),
      userId,
      sessionId,
      originalName: file.originalname,
      internalPath: absolutePath,
      sha256: `sha256:${sha256}`,
      size: file.size,
      mimeType: file.mimetype,
      status: 'active',
    });
  }

  async resolveBindings(
    sessionId: string,
    userId: string,
    requested: Array<{ slotId: string; fileId: string }>,
    modelContract: any,
  ): Promise<TrustedSlotBinding[]> {
    if (!Array.isArray(requested)) throw new BadRequestException('bindings must be an array');
    if (requested.length === 0) return [];
    const fileIds = [...new Set(requested.map((item) => item.fileId))];
    const refs = await this.files.find({
      fileId: { $in: fileIds },
      sessionId,
      userId,
      status: 'active',
    }).exec();
    const byId = new Map(refs.map((item) => [item.fileId, item]));
    if (byId.size !== fileIds.length) {
      throw new BadRequestException('One or more files do not belong to this user/session');
    }
    const contractSlots = new Map<string, any>(
      (Array.isArray(modelContract?.Required_slots) ? modelContract.Required_slots : [])
        .map((slot: any) => [String(slot?.Slot_id || ''), slot]),
    );
    const seen = new Set<string>();
    const trusted: TrustedSlotBinding[] = [];
    for (const item of requested) {
      if (!item.slotId || seen.has(item.slotId)) {
        throw new BadRequestException('slotId values must be non-empty and unique');
      }
      seen.add(item.slotId);
      const slot = contractSlots.get(item.slotId);
      if (!slot) throw new BadRequestException(`Unknown contract slot: ${item.slotId}`);
      const file = byId.get(item.fileId)!;
      const current = await this.bindings.findOne({ sessionId, slotId: item.slotId }).exec();
      let binding = current;
      if (!current || current.fileId !== item.fileId || current.inputHash !== file.sha256) {
        binding = await this.bindings.findOneAndUpdate(
          { sessionId, slotId: item.slotId },
          {
            $set: { fileId: item.fileId, inputHash: file.sha256 },
            $setOnInsert: { sessionId, slotId: item.slotId },
            $inc: { revision: 1 },
          },
          { upsert: true, new: true },
        ).exec();
      }
      trusted.push({
        slot_id: item.slotId,
        file_id: item.fileId,
        file_path: file.internalPath,
        input_hash: file.sha256,
        input_binding_revision: binding!.revision,
        required: slot.Required !== false,
      });
    }
    return trusted;
  }

  async resolveCurrentBindings(
    sessionId: string,
    userId: string,
    modelContract: any,
  ): Promise<TrustedSlotBinding[]> {
    const allowed = new Set(
      (Array.isArray(modelContract?.Required_slots) ? modelContract.Required_slots : [])
        .map((slot: any) => String(slot?.Slot_id || '')),
    );
    const current = await this.bindings.find({ sessionId, slotId: { $in: [...allowed] } }).exec();
    return this.resolveBindings(
      sessionId,
      userId,
      current.map((binding) => ({ slotId: binding.slotId, fileId: binding.fileId })),
      modelContract,
    );
  }

  private async hashFile(filePath: string): Promise<string> {
    return new Promise((resolve, reject) => {
      const hash = createHash('sha256');
      const stream = createReadStream(filePath);
      stream.on('data', (chunk) => hash.update(chunk));
      stream.on('end', () => resolve(hash.digest('hex')));
      stream.on('error', reject);
    });
  }
}
