"""Forward TCP connections on a port to TARGET (host:port). Bytes pass through unchanged.
    python3 forward.py <host:port> [listen_port]     (listen_port defaults to 8770)"""
import asyncio
import sys


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def serve(target_host, target_port, listen_host='0.0.0.0', listen_port=8770):
    """Start the forwarder and return the asyncio server (listen_port=0 picks a free port)."""
    async def handle(reader, writer):
        try:
            up_reader, up_writer = await asyncio.open_connection(target_host, target_port)
        except OSError:
            writer.close()
            return
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    return await asyncio.start_server(handle, listen_host, listen_port)


async def main(argv):
    host, port = argv[1].rsplit(':', 1)
    server = await serve(host, int(port), listen_port=int(argv[2]) if len(argv) > 2 else 8770)
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(main(sys.argv))
