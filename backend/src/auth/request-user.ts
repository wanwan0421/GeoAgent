import { HttpException, HttpStatus } from '@nestjs/common';
import type { Request } from 'express';
import { AuthService } from './auth.service';

function cookie(req: Request, key: string): string | undefined {
  const raw = req.headers.cookie;
  if (!raw) return undefined;
  for (const part of raw.split(';')) {
    const [name, ...value] = part.trim().split('=');
    if (name === key) return decodeURIComponent(value.join('='));
  }
  return undefined;
}

export async function resolveRequestUserId(req: Request, authService: AuthService): Promise<string> {
  const token = cookie(req, 'access_token') || (
    req.headers.authorization?.startsWith('Bearer ')
      ? req.headers.authorization.slice('Bearer '.length)
      : undefined
  );
  if (!token) {
    throw new HttpException('未登录', HttpStatus.UNAUTHORIZED);
  }
  return (await authService.me(token)).id;
}
