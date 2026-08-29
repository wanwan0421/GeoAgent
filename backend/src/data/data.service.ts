import { Injectable } from '@nestjs/common';
import * as fs from 'fs';
import * as path from 'path';
import { spawn } from 'child_process';

const CONVERTED_OUTPUT_DIR = './model-scripts/uploads/converted';

@Injectable()
export class DataService {
  // 使用 process.cwd() 获取项目根目录（更可靠）
  private readonly projectRoot = process.cwd();
  
  private readonly pythonConverterScript = path.join(
    this.projectRoot,
    'src',
    'data',
    'python',
    'geo_converter.py'
  );
  
  // Python 虚拟环境路径（支持 .venv 和 venv）
  private readonly pythonExe = this.findPythonExecutable();

  /**
   * 查找 Python 可执行文件
   * 支持 .venv 和 venv 两种虚拟环境目录名
   */
  private findPythonExecutable(): string {
    const possiblePaths = [
      path.join(this.projectRoot, '.venv', 'Scripts', 'python.exe'),
      path.join(this.projectRoot, '.venv', 'bin', 'python'),
      path.join(this.projectRoot, 'venv', 'Scripts', 'python.exe'),
      path.join(this.projectRoot, 'venv', 'bin', 'python'),
    ];

    for (const pythonPath of possiblePaths) {
      if (fs.existsSync(pythonPath)) {
        return pythonPath;
      }
    }

    // 如果虚拟环境不存在，尝试使用系统 Python
    return process.platform === 'win32' ? 'python.exe' : 'python';
  }

  /**
   * 将地理数据文件转换为 Mapbox 兼容格式
   * @param filePath 输入文件路径（绝对路径）
   * @param saveConverted 是否保存转换后的文件
   * @returns 转换结果
   */
  async convertToMapboxFormat(
    filePath: string,
    saveConverted: boolean = false,
  ): Promise<any> {
    return new Promise((resolve, reject) => {
      // 准备输出目录
      let outputDir: string | undefined = undefined;
      if (saveConverted) {
        outputDir = CONVERTED_OUTPUT_DIR;
        if (!fs.existsSync(outputDir)) {
          fs.mkdirSync(outputDir, { recursive: true });
        }
      }

      const args = ['convert', filePath];
      if (outputDir) {
        args.push(outputDir);
      }

      const python = spawn(this.pythonExe, [
        this.pythonConverterScript,
        ...args,
      ], {
        shell: process.platform === 'win32', // Windows 上需要 shell
        cwd: this.projectRoot,
        env: {
          ...process.env,
          PYTHONIOENCODING: 'utf-8',
          PYTHONUTF8: '1',
        },
        timeout: 5 * 60 * 1000, // 5 分钟超时
      });

      let stdoutData = '';
      let stderrData = '';
      let hasErrored = false;

      // 超时处理（防止无限期等待）
      const timeout = setTimeout(() => {
        if (!hasErrored) {
          hasErrored = true;
          python.kill('SIGTERM');
          reject(new Error(`Python 脚本执行超时，请检查文件大小或服务器资源`));
        }
      }, 5 * 60 * 1000);

      python.stdout.on('data', (data) => {
        stdoutData += data.toString();
      });

      python.stderr.on('data', (data) => {
        stderrData += data.toString();
      });

      python.on('close', (code) => {
        clearTimeout(timeout);
        
        if (hasErrored) {
          return; // 已经因为超时错误了
        }

        if (code !== 0) {
          reject(
            new Error(
              `地理数据转换失败: ${stderrData || '未知错误'}`,
            ),
          );
        } else {
          try {
            const lines = stdoutData.trim().split('\n');
            const lastLine = lines[lines.length - 1];
            
            const result = JSON.parse(lastLine);

            if (!result.success) {
              reject(new Error(result.error || '转换失败'));
            } else {
              resolve(result);
            }
          } catch (error) {
            reject(new Error(`解析转换结果失败: ${error}`));
          }
        }
      });

      python.on('error', (error) => {
        clearTimeout(timeout);
        
        if (!hasErrored) {
          hasErrored = true;
          reject(
            new Error(
              `执行转换脚本时出错: ${error.message}。` +
              `请确保已安装 Python 依赖: pip install -r requirements_geo.txt`,
            ),
          );
        }
      });
    });
  }

  /**
   * 检测文件是否为支持的地理数据格式
   * @param filePath 文件路径
   * @returns 是否支持
   */
  isSupportedGeoFormat(filePath: string): boolean {
    const ext = path.extname(filePath).toLowerCase();
    const supportedFormats = [
      '.shp',
      '.geojson',
      '.json',
      '.tif',
      '.tiff',
      '.geotiff',
      '.kml',
      '.gml',
    ];
    return supportedFormats.includes(ext);
  }
}
