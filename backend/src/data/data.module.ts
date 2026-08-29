import { Module } from '@nestjs/common';
import { DataController } from './data.controller';
import { DataService } from './data.service';
import { MongooseModule } from '@nestjs/mongoose';
import { AuthModule } from '../auth/auth.module';
import { Session, SessionSchema } from '../chat/schemas/session.schema';
import { FileBinding, FileBindingSchema, FileReference, FileReferenceSchema } from './schemas/file-reference.schema';
import { FileReferenceService } from './file-reference.service';

@Module({
  imports: [
    AuthModule,
    MongooseModule.forFeature([
      { name: Session.name, schema: SessionSchema },
      { name: FileReference.name, schema: FileReferenceSchema },
      { name: FileBinding.name, schema: FileBindingSchema },
    ]),
  ],
  controllers: [DataController],
  providers: [DataService, FileReferenceService],
  exports: [DataService, FileReferenceService],
})
export class DataModule {}
