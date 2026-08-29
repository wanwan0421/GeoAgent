import { BadRequestException } from '@nestjs/common';
import { FileReferenceService } from './file-reference.service';

describe('FileReferenceService', () => {
  const makeService = (references: any[]) => {
    const files = {
      find: jest.fn().mockReturnValue({ exec: jest.fn().mockResolvedValue(references) }),
    };
    const bindings = {
      findOne: jest.fn().mockReturnValue({ exec: jest.fn().mockResolvedValue(null) }),
      findOneAndUpdate: jest.fn().mockReturnValue({
        exec: jest.fn().mockResolvedValue({ revision: 1 }),
      }),
    };
    return {
      service: new FileReferenceService(files as any, bindings as any, {} as any),
      files,
      bindings,
    };
  };

  it('resolves only owned file IDs to trusted paths and binding revisions', async () => {
    const { service, files } = makeService([{
      fileId: 'file-1',
      internalPath: 'G:/trusted/file.tif',
      sha256: 'sha256:abc',
    }]);
    const result = await service.resolveBindings(
      'session-1',
      'user-1',
      [{ slotId: 'slot-1', fileId: 'file-1' }],
      { Required_slots: [{ Slot_id: 'slot-1', Required: true }] },
    );
    expect(files.find).toHaveBeenCalledWith(expect.objectContaining({
      sessionId: 'session-1', userId: 'user-1', status: 'active',
    }));
    expect(result).toEqual([{
      slot_id: 'slot-1',
      file_id: 'file-1',
      file_path: 'G:/trusted/file.tif',
      input_hash: 'sha256:abc',
      input_binding_revision: 1,
      required: true,
    }]);
  });

  it('rejects a file outside the requested user/session ownership set', async () => {
    const { service } = makeService([]);
    await expect(service.resolveBindings(
      'session-1',
      'user-1',
      [{ slotId: 'slot-1', fileId: 'foreign-file' }],
      { Required_slots: [{ Slot_id: 'slot-1' }] },
    )).rejects.toBeInstanceOf(BadRequestException);
  });
});
