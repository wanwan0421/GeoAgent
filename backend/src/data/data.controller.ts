import {
  Controller,
  Post,
  UploadedFile,
  UseInterceptors,
  BadRequestException,
  HttpCode,
  HttpStatus,
  Body,
  Query,
} from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import * as path from 'path';
import { Express as ExpressMulter } from 'multer';
import { Req } from '@nestjs/common';
import express from "express";
import { DataService } from './data.service';
import { FileReferenceService } from './file-reference.service';
import { createFileInterceptorConfig } from '../common/upload-config';
import { AuthService } from '../auth/auth.service';
import { resolveRequestUserId } from '../auth/request-user';

// 临时文件上传目录
const TEMP_UPLOAD_DIR = './model-scripts/uploads';

@Controller('api/data')
export class DataController {
  constructor(
    private readonly dataService: DataService,
    private readonly fileReferences: FileReferenceService,
    private readonly authService: AuthService,
  ) {}

  /**
   * 上传数据文件，获取临时路径
   * @param file 上传的文件
   * @param sessionId 会话ID（可选，用于关联数据）
   * @returns 返回上传结果和临时文件路径
   */
  private buildFileUrls(absolutePath: string, req: any): { fileUrl: string; fileRelativeUrl: string } {
    const uploadRoot = path.resolve(TEMP_UPLOAD_DIR);
    const relativeFilePath = path.relative(uploadRoot, absolutePath).replace(/\\/g, '/');
    const fileRelativeUrl = `/uploads/${relativeFilePath}`;
    const protocol = req?.headers?.['x-forwarded-proto'] || req?.protocol || 'http';
    const host = req?.headers?.host || 'localhost:3000';
    const fileUrl = `${protocol}://${host}${fileRelativeUrl}`;

    return { fileUrl, fileRelativeUrl };
  }
  @Post('upload')
  @HttpCode(HttpStatus.OK)
  @UseInterceptors(
    FileInterceptor('file', createFileInterceptorConfig({
      destination: TEMP_UPLOAD_DIR,
      maxFileSize: 500 * 1024 * 1024,
    })),
  )
  async uploadFile(
    @UploadedFile() file: ExpressMulter.File,
    @Body('sessionId') sessionId: string,
    @Req() req: express.Request,
  ): Promise<{
    success: boolean;
    message: string;
    fileName?: string;
    originalFileName?: string;
    fileUrl?: string;
    fileRelativeUrl?: string;
    fileSize?: number;
    mimeType?: string;
    fileId?: string;
    sha256?: string;
  }> {
    if (!file) {
      throw new BadRequestException('请选择要上传的文件');
    }

    try {
      if (!sessionId) throw new BadRequestException('sessionId 不能为空');
      const userId = await resolveRequestUserId(req, this.authService);
      // 返回绝对路径，确保跨服务访问时路径正确
      const absolutePath = path.resolve(file.path);
      const { fileUrl, fileRelativeUrl } = this.buildFileUrls(absolutePath, req);
      const reference = await this.fileReferences.register(file, absolutePath, sessionId, userId);

      return {
        success: true,
        message: '文件上传成功',
        fileName: file.filename,
        originalFileName: file.originalname,
        fileUrl,
        fileRelativeUrl,
        fileSize: file.size,
        mimeType: file.mimetype,
        fileId: reference.fileId,
        sha256: reference.sha256,
      };
    } catch (error) {
      throw new BadRequestException(`文件上传失败: ${error.message}`);
    }
  }

  /**
   * 上传并转换地理数据为 Mapbox 兼容格式
   * @param file 上传的地理数据文件
   * @param saveConverted 是否保存转换后的文件
   * @returns 转换结果（包含 GeoJSON 或栅格信息）
   */
  @Post('uploadAndConvert')
  @HttpCode(HttpStatus.OK)
  @UseInterceptors(
    FileInterceptor(
      'file',
      createFileInterceptorConfig({
        destination: TEMP_UPLOAD_DIR,
        maxFileSize: 500 * 1024 * 1024,
      }),
    ),
  )
  async uploadAndConvert(
    @UploadedFile() file: ExpressMulter.File,
    @Body('sessionId') sessionId: string,
    @Query('saveConverted') saveConverted?: string,
    @Req() req?: express.Request,
  ): Promise<any> {
    if (!file) {
      throw new BadRequestException('请选择要上传的文件');
    }

    try {
      if (!sessionId) throw new BadRequestException('sessionId 不能为空');
      const userId = await resolveRequestUserId(req as express.Request, this.authService);
      const absolutePath = path.resolve(file.path);
      const { fileUrl, fileRelativeUrl } = this.buildFileUrls(absolutePath, req);
      const reference = await this.fileReferences.register(file, absolutePath, sessionId, userId);

      // 检查是否为支持的地理数据格式
      if (!this.dataService.isSupportedGeoFormat(file.originalname)) {
        // 不支持的格式仍然上传，但不进行转换
        return {
          success: true,
          message: '文件上传成功（不支持的地理数据格式，未进行转换）',
          fileName: file.filename,
          originalFileName: file.originalname,
          fileSize: file.size,
          fileUrl,
          fileRelativeUrl,
          fileId: reference.fileId,
          sha256: reference.sha256,
          conversion: null,
          conversionStatus: 'unsupported',
        };
      }

      // 转换数据
      const shouldSave = saveConverted === 'true' || saveConverted === '1';
      const convertResult = await this.dataService.convertToMapboxFormat(
        absolutePath,
        shouldSave,
      );

      return {
        success: true,
        message: '文件上传并转换成功',
        fileName: file.filename,
        originalFileName: file.originalname,
        fileSize: file.size,
        fileUrl,
        fileRelativeUrl,
        fileId: reference.fileId,
        sha256: reference.sha256,
        conversion: convertResult,
        conversionStatus: 'success',
      };
    } catch (error) {
      throw new BadRequestException(
        `文件上传或转换失败: ${error.message}`,
      );
    }
  }

}
